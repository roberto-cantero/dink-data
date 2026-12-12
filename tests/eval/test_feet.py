"""The foot-error rows (docs/EVAL.md, "Foot error rows"), on synthetic clicks and tracks."""

from collections.abc import Mapping, Sequence

import numpy as np
import pyarrow as pa
import pytest

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.common import PlayerId, team_of
from dinkdata.contracts.feet import FOOT_LABELS, FootLabelRow, FootStatus
from dinkdata.contracts.players import KEYPOINTS, PlayerRow, players_table
from dinkdata.court.floor import court_to_image
from dinkdata.eval.feet import (
    ERROR,
    ERROR_FAR,
    ERROR_NEAR,
    ESTIMATED,
    METRICS,
    MISSED,
    OUT_OF_FRAME,
    STAGE,
    feet_notes,
    score_feet,
)
from dinkdata.eval.load import EvalSet, GoldFile, RunFiles, VideoInputs
from dinkdata.eval.missed import missed_notes
from tests.eval.event_logs import camera

CAM = camera("dtl_high")
ALL = (ERROR, ERROR_NEAR, ERROR_FAR, MISSED, OUT_OF_FRAME, ESTIMATED)
RUN_ROWS = (ERROR, ERROR_NEAR, ERROR_FAR, MISSED, ESTIMATED)
Point = tuple[float, float]
Entry = Point | str
"""A court point the labeller clicked, SKY, or "hidden" or "out_of_frame"."""
SKY = "sky"

IDS: tuple[PlayerId, ...] = ("p1", "p2", "p3", "p4")
FAR_A, FAR_B, NEAR_A, NEAR_B = (5.0, 2.0), (15.0, 2.0), (5.0, 42.0), (15.0, 42.0)


def clicks(frames: Mapping[int, Sequence[Entry]], cam: CameraCalibration = CAM) -> pa.Table:
    """Foot clicks: each court point becomes the pixel the camera sees it at. SKY is a
    visible click at the top of the picture, above the horizon, which no floor point maps to."""
    size = (cam.image_size.width, cam.image_size.height)
    rows = []
    for frame, entries in sorted(frames.items()):
        for entry in entries:
            status: FootStatus
            if entry == SKY:
                x, y = cam.image_size.width / 2, 0.0
                status = "visible"
            elif isinstance(entry, str):
                x = y = None
                status = entry  # type: ignore[assignment]
            else:
                x, y = court_to_image(cam, np.array([entry]), video_size=size)[0].tolist()
                status = "visible"
            rows.append(
                FootLabelRow(frame=frame, t=frame / 100, x=x, y=y, status=status, split="dev")
            )
    return FOOT_LABELS.table(rows)


def tracks(
    frames: Mapping[int, Sequence[Point | None]],
    ids: Sequence[PlayerId | None] | None = None,
    estimated: Sequence[int] = (),
):
    """A players table: on each frame, one track per point. None is a player with no foot.
    The tracks in `estimated` have feet estimated from the hips."""
    rows = []
    for frame, points in sorted(frames.items()):
        names: Sequence[PlayerId | None] = ids or IDS[: len(points)]
        for track, (point, pid) in enumerate(zip(points, names, strict=True), start=1):
            rows.append(
                PlayerRow(
                    frame=frame,
                    t=frame / 100,
                    player_id=pid,
                    track_id=track,
                    team=None if pid is None else team_of(pid),
                    box=(0.0, 0.0, 10.0, 20.0),
                    keypoints=[(0.0, 0.0, 0.0)] * KEYPOINTS,
                    foot_court=point,
                    estimated_foot=track in estimated,
                    conf=0.9,
                    foot_conf=None if point is None else 0.9,
                )
            )
    return players_table(rows)


def video(
    n: int,
    gold: pa.Table | None,
    players: pa.Table | None,
    cam: CameraCalibration | None = CAM,
    setup: str = "dtl_high",
) -> VideoInputs:
    video_id = f"v_5eed00000000e{n:03d}"
    return VideoInputs(
        video_id=video_id,
        camera_id=CAM.camera_id,
        setup=setup,  # type: ignore[arg-type]
        run=RunFiles(players=players),
        gold_events=None,
        gold_rallies=None,
        gold_ball=None,
        camera=cam,
        gold_feet=None if gold is None else GoldFile("feet", video_id, "marti", 1, gold),
    )


def eval_set(*videos: VideoInputs) -> EvalSet:
    return EvalSet(run_id="r_synthetic", split="dev", videos=list(videos))


def table(rows, setup="all"):
    """metric: (value, n), or the status and reason when the row isn't ok."""
    return {
        r.metric: (r.value, r.n) if r.status == "ok" else (r.status, r.reason)
        for r in rows
        if r.setup == setup
    }


FOUR = [FAR_A, FAR_B, NEAR_A, NEAR_B]


def test_a_run_on_every_clicked_foot_has_no_error():
    rows = score_feet(eval_set(video(1, clicks({10: FOUR}), tracks({10: FOUR}))))
    assert table(rows)[ERROR] == (pytest.approx(0, abs=1e-4), 4)
    assert table(rows)[MISSED] == (0, 4)
    assert {r.stage for r in rows} == {STAGE}


def test_feet_pair_by_distance_whatever_the_run_calls_the_players():
    swapped = [NEAR_B, NEAR_A, FAR_B, FAR_A]
    rows = score_feet(eval_set(video(1, clicks({10: FOUR}), tracks({10: swapped}))))
    assert table(rows)[ERROR] == (pytest.approx(0, abs=1e-4), 4)


def test_the_error_is_the_median_distance_in_feet():
    """Off by 0, 1, 2 and 3 ft: the median is 1.5."""
    run = [FAR_A, (15.0, 3.0), (5.0, 40.0), (18.0, 42.0)]
    rows = score_feet(eval_set(video(1, clicks({10: FOUR}), tracks({10: run}))))
    assert table(rows)[ERROR] == (pytest.approx(1.5, abs=1e-4), 4)


def test_near_and_far_split_at_the_net_by_the_gold_point():
    """The far feet are off by 1 ft and the near feet by 3 ft."""
    run = [(5.0, 3.0), (15.0, 3.0), (5.0, 39.0), (15.0, 39.0)]
    rows = table(score_feet(eval_set(video(1, clicks({10: FOUR}), tracks({10: run})))))
    assert rows[ERROR_FAR] == (pytest.approx(1, abs=1e-4), 2)
    assert rows[ERROR_NEAR] == (pytest.approx(3, abs=1e-4), 2)


def test_a_clicked_foot_with_no_run_foot_left_to_pair_is_missed():
    """The run has 2 feet for 3 visible clicks. The hidden player isn't counted."""
    gold = clicks({10: [FAR_A, FAR_B, NEAR_A, "hidden"]})
    rows = table(score_feet(eval_set(video(1, gold, tracks({10: [FAR_A, NEAR_A]})))))
    assert rows[MISSED] == (pytest.approx(1 / 3), 3)
    assert rows[ERROR] == (pytest.approx(0, abs=1e-4), 2)


def test_run_rows_without_a_player_id_or_a_foot_point_are_not_used():
    run = tracks({10: [FAR_A, FAR_B, NEAR_A, None, NEAR_B]}, ids=["p1", "p2", "p3", "p4", None])
    rows = table(score_feet(eval_set(video(1, clicks({10: FOUR}), run))))
    assert rows[MISSED] == (pytest.approx(1 / 4), 4)


def test_a_frame_with_fewer_than_4_entries_is_left_out():
    gold = clicks({10: FOUR, 20: [FAR_A, FAR_B, NEAR_A]})
    rows = table(score_feet(eval_set(video(1, gold, tracks({10: FOUR, 20: [NEAR_B] * 3})))))
    assert rows[ERROR][1] == 4
    assert rows[MISSED] == (0, 4)


def test_the_out_of_frame_share_counts_every_entry_of_finished_frames():
    gold = clicks({10: [FAR_A, FAR_B, NEAR_A, "out_of_frame"], 20: FOUR})
    rows = table(score_feet(eval_set(video(1, gold, tracks({10: FOUR, 20: FOUR})))))
    assert rows[OUT_OF_FRAME] == (pytest.approx(1 / 8), 8)


def test_rows_come_per_setup_too():
    one = video(1, clicks({10: FOUR}), tracks({10: FOUR}), setup="dtl_high")
    run = [(5.0, 4.0), (15.0, 4.0), (5.0, 40.0), (15.0, 40.0)]
    two = video(2, clicks({10: FOUR}), tracks({10: run}), setup="diagonal")
    rows = score_feet(eval_set(one, two))
    assert table(rows, "dtl_high")[ERROR] == (pytest.approx(0, abs=1e-4), 4)
    assert table(rows, "diagonal")[ERROR] == (pytest.approx(2, abs=1e-4), 4)
    assert table(rows)[ERROR][1] == 8


def test_no_foot_clicks_is_not_measured():
    rows = table(score_feet(eval_set(video(1, None, tracks({10: FOUR})))))
    assert rows == {m: ("not_measured", "no video of the split has foot clicks") for m in ALL}


def test_no_players_parquet_anywhere_is_not_run_but_the_clicks_still_count_out_of_frame():
    gold = clicks({10: [FAR_A, FAR_B, NEAR_A, "out_of_frame"]})
    rows = table(score_feet(eval_set(video(1, gold, None))))
    for metric in RUN_ROWS:
        assert rows[metric] == ("not_run", "the run has no players.parquet")
    assert rows[OUT_OF_FRAME] == (pytest.approx(1 / 4), 4)


def test_a_clicked_video_the_run_skipped_counts_as_all_missed():
    es = eval_set(
        video(1, clicks({10: FOUR}), tracks({10: FOUR})), video(2, clicks({10: FOUR}), None)
    )
    rows = table(score_feet(es))
    assert rows[MISSED] == (pytest.approx(4 / 8), 8)
    assert rows[ERROR][1] == 4
    assert (
        "v_5eed00000000e002 has foot clicks but no players.parquet in the run. "
        "It counts as all missed." in missed_notes(es)
    )


def test_a_clicked_video_with_no_calibration_is_left_out_with_a_note():
    es = eval_set(
        video(1, clicks({10: FOUR}), tracks({10: FOUR})),
        video(2, clicks({10: FOUR}), tracks({10: [FAR_A]}), cam=None),
    )
    rows = table(score_feet(es))
    assert rows[MISSED] == (0, 4)
    assert feet_notes(es) == [
        "v_5eed00000000e002 has foot clicks, but its events.json names no calibration. "
        "The foot error and missed rows leave it out."
    ]


def test_no_clicked_video_with_a_calibration_is_not_measured():
    rows = table(score_feet(eval_set(video(1, clicks({10: FOUR}), tracks({10: FOUR}), cam=None))))
    reason = "no video with foot clicks has a calibration in its events.json"
    for metric in RUN_ROWS:
        assert rows[metric] == ("not_measured", reason)


def test_only_unfinished_frames_is_not_measured():
    rows = table(score_feet(eval_set(video(1, clicks({10: [FAR_A]}), tracks({10: FOUR})))))
    reason = "no frame has all 4 players marked"
    assert all(rows[m] == ("not_measured", reason) for m in ALL)


def test_the_metrics_say_which_way_is_better():
    better = {m.name: m.better for m in METRICS}
    assert better == {
        ERROR: "lower",
        ERROR_NEAR: "lower",
        ERROR_FAR: "lower",
        MISSED: "lower",
        OUT_OF_FRAME: "information",
        ESTIMATED: "information",
    }
    assert all(m.stage == STAGE and m.gold == ("feet",) for m in METRICS)


def test_a_foot_estimated_from_the_hips_is_counted_but_never_paired():
    """Track 3 stands on the clicked foot, but the run guessed it from the hips."""
    run = tracks({10: FOUR}, estimated=[3])
    rows = table(score_feet(eval_set(video(1, clicks({10: FOUR}), run))))
    assert rows[ESTIMATED] == (pytest.approx(1 / 4), 4)
    assert rows[MISSED] == (pytest.approx(1 / 4), 4)
    assert rows[ERROR] == (pytest.approx(0, abs=1e-4), 3)


def test_no_calibration_is_not_measured_even_when_the_run_skipped_a_clicked_video():
    es = eval_set(
        video(1, clicks({10: FOUR}), tracks({10: FOUR}), cam=None),
        video(2, clicks({10: FOUR}), None, cam=None),
    )
    rows = table(score_feet(es))
    reason = "no video with foot clicks has a calibration in its events.json"
    assert all(rows[m] == ("not_measured", reason) for m in RUN_ROWS)


def test_a_click_the_calibration_cant_place_is_left_out_and_noted():
    """Robby on #162: it's a calibration problem, not the run's, so it isn't missed."""
    gold = clicks({10: [FAR_A, FAR_B, NEAR_A, SKY]})
    es = eval_set(video(1, gold, tracks({10: [FAR_A, FAR_B, NEAR_A]})))
    rows = table(score_feet(es))
    assert rows[MISSED] == (0, 3)
    assert rows[ERROR] == (pytest.approx(0, abs=1e-4), 3)
    assert rows[OUT_OF_FRAME] == (0, 4)
    assert feet_notes(es) == [
        "v_5eed00000000e001 has 1 foot click its calibration can't place on the court. "
        "The foot error and missed rows leave it out."
    ]


def test_a_video_whose_clicks_all_fail_to_map_has_no_missed_feet_to_count():
    gold = clicks({10: [SKY, SKY, "hidden", "out_of_frame"]})
    es = eval_set(
        video(1, gold, tracks({10: FOUR})), video(2, clicks({10: FOUR}), tracks({10: FOUR}))
    )
    rows = table(score_feet(es))
    assert rows[MISSED] == (0, 4)
    assert "v_5eed00000000e001 has 2 foot clicks its calibration can't place on the court. " in (
        " ".join(feet_notes(es))
    )
