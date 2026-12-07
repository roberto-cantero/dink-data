"""The ball rows, from hand-built frames whose numbers can be worked out by hand."""

from collections.abc import Sequence
from dataclasses import replace

import pytest

from dinkdata.contracts.ball import BALL, BALL_LABELS, BallLabelRow, BallRow
from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.common import CameraSetup
from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.eval.ball import score_ball, unsized_notes
from dinkdata.eval.load import EvalSet, GoldFile, RunFiles, VideoInputs
from tests.contracts.examples import example
from tests.eval.bucket import C1

GOLD_X, GOLD_Y = 600.0, 400.0
CLICKED, FILLED, HIDDEN, HIDDEN_KEY = "clicked", "filled", "hidden", "hidden_key"
NO_ROW = "no row"
Frame = tuple[str, float | str | None]
"""A labelled frame's kind, and the run's answer: how many pixels right of the gold position the
run puts the ball, None when it says not visible, or NO_ROW when ball.parquet skips the frame."""


def camera(height: int) -> CameraCalibration:
    data = example("camera") | {
        "image_size": {"width": height * 16 // 9, "height": height},
        "overlay_masks": [],
    }
    data["intrinsics"] = data["intrinsics"] | {"cx": 100.0, "cy": 100.0}
    return CameraCalibration.model_validate(data)


def video(
    n: int,
    frames: Sequence[Frame],
    *,
    setup: CameraSetup | None = "dtl_low",
    height: int | None = 1080,
    with_run: bool = True,
    with_gold: bool = True,
    unlabelled_predictions: int = 0,
) -> VideoInputs:
    video_id = f"v_5eed00000000e{n:03d}"
    labels, balls = [], []
    for i, (kind, offset) in enumerate(frames):
        frame, t, visible = 100 + i, 10 + i / 10, kind in (CLICKED, FILLED)
        labels.append(
            BallLabelRow(
                frame=frame,
                t=t,
                x=GOLD_X if visible else None,
                y=GOLD_Y if visible else None,
                visible=visible,
                clicked=kind in (CLICKED, HIDDEN_KEY),
                split="dev",
            )
        )
        if offset != NO_ROW:
            balls.append(ball(frame, t, None if offset is None else GOLD_X + float(offset)))
    balls += [ball(1000 + i, 500 + i / 10, 50.0) for i in range(unlabelled_predictions)]
    return VideoInputs(
        video_id=video_id,
        camera_id=C1,
        setup=setup,
        run=RunFiles(ball=BALL.table(balls) if with_run else None),
        gold_events=None,
        gold_rallies=None,
        gold_ball=GoldFile("ball", video_id, "robby", 1, BALL_LABELS.table(labels))
        if with_gold
        else None,
        camera=None if height is None else camera(height),
    )


def ball(frame: int, t: float, x: float | None) -> BallRow:
    return BallRow(
        frame=frame,
        t=t,
        x=x,
        y=None if x is None else GOLD_Y,
        visible=x is not None,
        conf=0.9,
        interpolated=False,
        peaks=[],
    )


def eval_set(*videos: VideoInputs) -> EvalSet:
    return EvalSet(run_id="r_synthetic", split="dev", videos=list(videos))


def score(*videos: VideoInputs) -> dict[tuple[str, str], EvalRow]:
    rows = score_ball(eval_set(*videos))
    assert {r.stage for r in rows} == {"ball"}
    found = {(r.metric, r.setup): r for r in rows}
    assert len(found) == len(rows)
    return found


def values(rows: dict[tuple[str, str], EvalRow], radius: int, prefix: str = "", setup="all"):
    """(value, n) of precision, recall, F1 and median error at `radius`."""
    names = ("precision", "recall", "f1", "median_error")
    found = [rows[f"{prefix}{name}_{radius}px", setup] for name in names]
    return [(r.value, r.n) for r in found]


# 6 clicked balls: 5 guesses at 0, 5, 8, 15 and 30 px, and 1 miss. 3 hidden frames, 2 with a guess.
CLIP: list[Frame] = [
    (CLICKED, 0),
    (CLICKED, 5),
    (CLICKED, 8),
    (CLICKED, 15),
    (CLICKED, 30),
    (CLICKED, None),
    (HIDDEN_KEY, 3),
    (HIDDEN, 3),
    (HIDDEN, None),
]


def test_precision_recall_f1_and_median_error_at_each_radius():
    rows = score(video(1, CLIP))
    # 7 guesses, 6 balls. 2 guesses are within 5 px, 3 within 10 and 4 within 20.
    assert values(rows, 5) == [
        (pytest.approx(2 / 7), 7),
        (pytest.approx(2 / 6), 6),
        (pytest.approx(4 / 13), 9),
        (2.5, 2),
    ]
    assert values(rows, 10) == [
        (pytest.approx(3 / 7), 7),
        (pytest.approx(3 / 6), 6),
        (pytest.approx(6 / 13), 9),
        (5.0, 3),
    ]
    assert values(rows, 20) == [
        (pytest.approx(4 / 7), 7),
        (pytest.approx(4 / 6), 6),
        (pytest.approx(8 / 13), 9),
        (6.5, 4),
    ]


def test_the_radius_scales_with_the_video_height():
    # At 540p, 5 px is 10 px at 1080p. At 2160p, 20 px is.
    half = score(video(1, [(CLICKED, 5), (CLICKED, 6)], height=540))
    assert values(half, 10) == [(0.5, 2), (0.5, 2), (0.5, 2), (10.0, 1)]
    double = score(video(1, [(CLICKED, 20), (CLICKED, 21)], height=2160))
    assert values(double, 10) == [(0.5, 2), (0.5, 2), (0.5, 2), (10.0, 1)]


def test_filled_frames_get_their_own_rows():
    rows = score(video(1, [(CLICKED, 0), (CLICKED, 50), (FILLED, 4), (FILLED, 4), (FILLED, None)]))
    assert values(rows, 10) == [(0.5, 2), (0.5, 2), (0.5, 2), (0.0, 1)]
    assert values(rows, 10, "filled_") == [
        (1.0, 2),
        (pytest.approx(2 / 3), 3),
        (pytest.approx(0.8), 3),
        (4.0, 2),
    ]


def test_every_hidden_frame_counts_toward_the_gate_and_none_toward_the_filled_rows():
    frames: list[Frame] = [(CLICKED, 0), (FILLED, 0), (HIDDEN_KEY, 0), (HIDDEN, 0), (HIDDEN, 0)]
    rows = score(video(1, frames))
    assert (rows["precision_10px", "all"].value, rows["precision_10px", "all"].n) == (0.25, 4)
    assert rows["recall_10px", "all"].value == 1.0
    assert rows["filled_precision_10px", "all"].value == 1.0


def test_predictions_on_unlabelled_frames_do_not_count():
    with_extra = score(video(1, CLIP, unlabelled_predictions=20))
    assert values(with_extra, 10) == values(score(video(1, CLIP)), 10)


def test_a_labelled_frame_without_a_ball_row_is_a_miss():
    rows = score(video(1, [(CLICKED, 0), (CLICKED, NO_ROW), (HIDDEN, NO_ROW)]))
    assert values(rows, 10) == [(1.0, 1), (0.5, 2), (pytest.approx(2 / 3), 3), (0.0, 1)]


def test_a_gold_video_without_ball_parquet_counts_as_all_missed():
    rows = score(
        video(1, [(CLICKED, 0), (CLICKED, 2)]),
        video(2, [(CLICKED, 0), (CLICKED, 0), (FILLED, 0)], with_run=False, height=None),
    )
    assert values(rows, 10) == [(1.0, 2), (0.5, 4), (pytest.approx(2 / 3), 4), (1.0, 2)]
    recall, precision = rows["recall_10px", "all"], rows["precision_10px", "all"]
    assert (recall.lo, recall.hi) == (0.0, 1.0)
    assert (precision.lo, precision.hi) == (1.0, 1.0)
    assert rows["filled_recall_10px", "all"].value == 0.0


def test_rows_per_setup_in_catalog_order():
    rows = score(
        video(1, [(CLICKED, 0), (FILLED, 0)], setup="diagonal"),
        video(2, [(CLICKED, 50)], setup="dtl_low"),
        video(3, [(CLICKED, 0)], setup=None),
    )
    assert [s for m, s in rows if m == "recall_10px"] == ["all", "dtl_low", "diagonal"]
    assert rows["recall_10px", "all"].value == pytest.approx(2 / 3)
    assert rows["recall_10px", "dtl_low"].value == 0.0
    assert rows["recall_10px", "diagonal"].value == 1.0
    # dtl_low has no filled frames, so its filled cells stay empty.
    assert [s for m, s in rows if m == "filled_recall_10px"] == ["all", "diagonal"]


def test_a_video_without_gold_is_left_out():
    rows = score(video(1, CLIP), video(2, [(CLICKED, 0)], with_gold=False))
    assert values(rows, 10) == values(score(video(1, CLIP)), 10)


def test_a_run_without_ball_parquet_is_not_run():
    rows = score(video(1, CLIP, with_run=False))
    assert len(rows) == 24
    assert {(r.setup, r.status, r.reason) for r in rows.values()} == {
        ("all", "not_run", "the run has no ball.parquet on any video of the split")
    }


def test_no_ball_labels_is_not_measured():
    rows = score(video(1, CLIP, with_gold=False))
    assert len(rows) == 24
    assert {(r.setup, r.status, r.reason) for r in rows.values()} == {
        ("all", "not_measured", "no scored video has clicked or hidden frames"),
        ("all", "not_measured", "no scored video has filled frames"),
    }


def test_a_metric_with_nothing_to_divide_by_is_not_measured():
    rows = score(video(1, [(CLICKED, None)]))
    assert rows["precision_10px", "all"].reason == "all: the run marks no ball on the scored frames"
    assert rows["median_error_10px", "all"].reason == "all: no prediction is within 10 px"
    assert (rows["recall_10px", "all"].value, rows["f1_10px", "all"].value) == (0.0, 0.0)
    hidden = score(video(1, [(HIDDEN, 0)]))
    assert (
        hidden["recall_10px", "all"].reason == "all: gold has no visible ball on the scored frames"
    )
    assert hidden["precision_10px", "all"].value == 0.0
    empty = score(video(1, [(HIDDEN, None)]))
    assert empty["f1_10px", "all"].reason == "all: neither gold nor the run has a ball"


def test_a_video_without_an_image_size_is_left_out_and_noted():
    unsized = video(1, [(CLICKED, 0), (HIDDEN, 0)], height=None)
    sized = video(2, CLIP, setup="diagonal")
    rows = score(unsized, sized)
    assert values(rows, 10) == values(score(sized), 10)
    assert ("recall_10px", "dtl_low") not in rows
    assert unsized_notes(eval_set(unsized, sized)) == [
        "Left v_5eed00000000e001 out of the ball rows: its camera has no calibration, which "
        "gives the image size."
    ]


def test_a_skipped_video_is_missed_even_without_an_image_size():
    skipped = video(1, [(CLICKED, 0)], height=None, with_run=False)
    sized = video(2, [(CLICKED, 0)])
    assert score(skipped, sized)["recall_10px", "all"].value == 0.5
    assert unsized_notes(eval_set(skipped, sized)) == []


def test_no_image_size_on_any_ball_gold_video_is_not_measured():
    rows = score(
        video(1, [(CLICKED, 0), (FILLED, 0)], height=None),
        video(2, [(CLICKED, 0), (FILLED, 0)], height=None, with_run=False),
        video(3, [(CLICKED, 0)], with_gold=False),
    )
    assert len(rows) == 24
    assert {(r.setup, r.status, r.reason) for r in rows.values()} == {
        ("all", "not_measured", "no video with ball labels has a calibration for its image size")
    }


def test_the_fallback_calibration_gives_the_image_size():
    sized = video(1, [(CLICKED, 5), (CLICKED, 6)], height=540)
    fallback = replace(sized, camera=None, fallback_camera=sized.camera)
    assert values(score(fallback), 10) == [(0.5, 2), (0.5, 2), (0.5, 2), (10.0, 1)]


def test_precision_and_median_error_intervals_leave_skipped_videos_out():
    ran = [video(n, [(CLICKED, 0 if n < 5 else 50), (CLICKED, n)]) for n in range(1, 7)]
    skipped = [video(n, [(CLICKED, 0)], with_run=False) for n in range(7, 13)]
    alone, together = score(*ran), score(*ran, *skipped)
    for metric in ("precision_10px", "median_error_10px"):
        a, b = alone[metric, "all"], together[metric, "all"]
        assert (a.value, a.lo, a.hi, a.n) == (b.value, b.lo, b.hi, b.n)
    assert together["recall_10px", "all"].n == 18


def test_skipped_videos_are_missed_when_no_gold_video_has_an_image_size():
    skipped = video(1, [(CLICKED, 0)], height=None, with_run=False)
    unlabelled = video(2, [(CLICKED, 0)], with_gold=False)
    rows = score(skipped, unlabelled)
    assert (rows["recall_10px", "all"].value, rows["recall_10px", "all"].n) == (0.0, 1)
