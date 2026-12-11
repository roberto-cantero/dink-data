"""The calibration row and the rows not measured in v1."""

import dataclasses

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.camera_clicks import CameraClicks
from dinkdata.contracts.game_log import EventLog
from dinkdata.court.review import Review
from dinkdata.court.solver import solve
from dinkdata.eval.calibration import (
    Measure,
    Reviewed,
    calibration_rows,
    review_notes,
    review_rows,
    score_calibration,
)
from dinkdata.eval.load import EvalSet, RunFiles, VideoInputs
from dinkdata.eval.pending import score_not_measured
from tests.contracts.examples import example
from tests.court.clicks import drafted
from tests.eval.bucket import C1, C2, C3, events


def camera(camera_id: str, version: int, setup: str, error: float) -> CameraCalibration:
    data = example("camera") | {
        "camera_id": camera_id,
        "version": version,
        "setup": setup,
        "reprojection_error_px": error,
    }
    return CameraCalibration.model_validate(data)


def video(n: int, cam: CameraCalibration | None, with_events: bool = True) -> VideoInputs:
    video_id = f"v_5eed00000000e{n:03d}"
    log = None
    if with_events:
        ref = None if cam is None else (cam.camera_id, cam.version)
        log = EventLog.model_validate(events(video_id, ref))
    return VideoInputs(
        video_id=video_id,
        camera_id=cam.camera_id if cam else C1,
        setup=cam.setup if cam else None,
        run=RunFiles(events=log),
        gold_events=None,
        gold_rallies=None,
        gold_ball=None,
        camera=cam,
    )


def eval_set(*videos: VideoInputs) -> EvalSet:
    return EvalSet(run_id="r_synthetic", split="dev", videos=list(videos))


def test_calibration_rows_work_from_calibrations_alone():
    cameras = [
        camera(C1, 1, "dtl_low", 2.0),
        camera(C2, 1, "diagonal", 3.0),
        camera(C3, 1, "dtl_low", 4.0),
    ]
    assert calibration_rows(cameras) == [
        Measure("all", 3.0, 2.0, 4.0, 3),
        Measure("dtl_low", 3.0, 2.0, 4.0, 2),
        Measure("diagonal", 3.0, 3.0, 3.0, 1),
    ]


def test_a_calibration_shared_by_two_videos_counts_once():
    shared = camera(C1, 2, "dtl_low", 2.0)
    assert calibration_rows([shared, shared])[0] == Measure("all", 2.0, 2.0, 2.0, 1)


def test_no_calibrations_gives_no_rows():
    assert calibration_rows([]) == []


def test_score_calibration_gives_rows_for_the_run():
    rows = score_calibration(
        eval_set(video(1, camera(C1, 1, "dtl_low", 2.0)), video(2, camera(C2, 1, "diagonal", 3.0)))
    )
    reason = "no calibration the run names has a clicks.json the solver can refit"
    assert [(r.setup, r.stage, r.metric, r.value, r.lo, r.hi, r.n, r.status) for r in rows] == [
        ("all", "calibration", "held_back_error_px", 2.5, 2.0, 3.0, 2, "ok"),
        ("dtl_low", "calibration", "held_back_error_px", 2.0, 2.0, 2.0, 1, "ok"),
        ("diagonal", "calibration", "held_back_error_px", 3.0, 3.0, 3.0, 1, "ok"),
        ("all", "calibration", "review_error_px", None, None, None, 0, "not_measured"),
        ("all", "calibration", "flagged_for_review", None, None, None, 0, "not_measured"),
    ]
    assert [r.reason for r in rows[3:]] == [reason, reason]


def reviewed_camera(
    camera_id: str, setup: str, error_px: float, keypoint_px: float = 1.0
) -> Reviewed:
    result = Review(
        held_back_px={},
        error_px=error_px,
        threshold_px=6.0,
        keypoint_px={"far_left_corner": keypoint_px},
        keypoint_threshold_px=11.5,
    )
    return Reviewed(camera(camera_id, 1, setup, 1.0), result)


def test_review_rows_give_the_mean_review_error_and_the_flagged_share():
    errors, flagged = review_rows(
        [
            reviewed_camera(C1, "dtl_low", 2.0),
            reviewed_camera(C2, "dtl_low", 7.0),
            reviewed_camera(C3, "diagonal", 6.0),
        ]
    )
    assert [(m.setup, m.value, m.n) for m in errors] == [
        ("all", 5.0, 3),
        ("dtl_low", 4.5, 2),
        ("diagonal", 6.0, 1),
    ]
    # 6.0 px is at the threshold, not over it, so only 7.0 px is flagged.
    assert [(m.setup, m.value, m.n) for m in flagged] == [
        ("all", 1 / 3, 3),
        ("dtl_low", 0.5, 2),
        ("diagonal", 0.0, 1),
    ]


def test_one_keypoint_over_its_threshold_counts_as_flagged():
    _, flagged = review_rows(
        [
            reviewed_camera(C1, "dtl_low", 2.0, keypoint_px=12.0),
            reviewed_camera(C2, "dtl_low", 2.0, keypoint_px=11.5),
        ]
    )
    # 11.5 px is at the keypoint threshold, not over it.
    assert [(m.setup, m.value) for m in flagged] == [("all", 0.5), ("dtl_low", 0.5)]


def synthetic_pair(shift: float) -> tuple[CameraCalibration, CameraClicks]:
    """A synthetic camera's clicks with the far-left corner and its snapped points moved, and
    the calibration solved from them, renamed to C1 v1 as eval sees them."""
    clicks = drafted((shift, shift))
    fitted = solve(clicks, setup="dtl_high").camera
    clicks = clicks.model_copy(update={"camera_id": C1})
    return fitted.model_copy(update={"camera_id": C1}), clicks


def test_score_calibration_reviews_the_runs_calibrations_from_their_clicks():
    cam, clicks = synthetic_pair(40.0)
    base = video(1, cam)
    rows = score_calibration(eval_set(dataclasses.replace(base, camera_clicks=clicks)))
    by_metric = {(r.metric, r.setup): r for r in rows}
    error = by_metric["review_error_px", "all"].value
    assert error is not None and error > 6.0
    assert by_metric["flagged_for_review", "all"].value == 1.0
    (note,) = review_notes(eval_set(dataclasses.replace(base, camera_clicks=clicks)))
    assert note.startswith(f"{C1} v1 is flagged for review: its review error is ")
    assert "over 6.00 px" in note
    assert note.endswith(" px.")


def test_a_calibration_without_clicks_is_noted():
    assert review_notes(eval_set(video(1, camera(C1, 1, "dtl_low", 2.0)))) == [
        f"{C1} v1 has no clicks.json, so the review rows leave it out."
    ]


def test_a_run_without_events_is_not_run():
    rows = score_calibration(eval_set(video(1, None, with_events=False)))
    assert [(r.metric, r.setup, r.status) for r in rows] == [
        ("held_back_error_px", "all", "not_run"),
        ("review_error_px", "all", "not_run"),
        ("flagged_for_review", "all", "not_run"),
    ]
    assert {r.reason for r in rows} == {
        "the run has no events.json, which names each video's calibration"
    }


def test_events_without_a_calibration_are_not_measured():
    rows = score_calibration(eval_set(video(1, None)))
    assert {(r.status, r.reason) for r in rows} == {
        ("not_measured", "no events.json in the run names a calibration")
    }
    assert len(rows) == 3


def test_gpu_time_and_marker_are_not_measured():
    rows = score_not_measured(eval_set(video(1, None)))
    assert [(r.stage, r.metric, r.setup, r.status, r.reason) for r in rows] == [
        (
            "highlights",
            "marker_on_right_player",
            "all",
            "not_measured",
            "the marker has no gold reference yet",
        ),
        (
            "gpu_time",
            "gpu_seconds_per_video",
            "all",
            "not_measured",
            "waits for #54 to record GPU time in a run",
        ),
    ]
