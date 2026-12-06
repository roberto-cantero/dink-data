"""The calibration row and the rows not measured in v1."""

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.game_log import EventLog
from dinkdata.eval.calibration import Measure, calibration_rows, score_calibration
from dinkdata.eval.load import EvalSet, RunFiles, VideoInputs
from dinkdata.eval.pending import score_not_measured
from tests.contracts.examples import example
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
    assert [(r.setup, r.stage, r.metric, r.value, r.lo, r.hi, r.n, r.status) for r in rows] == [
        ("all", "calibration", "held_back_error_px", 2.5, 2.0, 3.0, 2, "ok"),
        ("dtl_low", "calibration", "held_back_error_px", 2.0, 2.0, 2.0, 1, "ok"),
        ("diagonal", "calibration", "held_back_error_px", 3.0, 3.0, 3.0, 1, "ok"),
    ]


def test_a_run_without_events_is_not_run():
    (row,) = score_calibration(eval_set(video(1, None, with_events=False)))
    assert (row.setup, row.status, row.value) == ("all", "not_run", None)
    assert row.reason == "the run has no events.json, which names each video's calibration"


def test_events_without_a_calibration_are_not_measured():
    (row,) = score_calibration(eval_set(video(1, None)))
    assert (row.status, row.reason) == (
        "not_measured",
        "no events.json in the run names a calibration",
    )


def test_gpu_time_foot_error_and_marker_are_not_measured():
    rows = score_not_measured(eval_set(video(1, None)))
    assert [(r.stage, r.metric, r.setup, r.status, r.reason) for r in rows] == [
        ("players", "foot_error_ft", "all", "not_measured", "waits for a foot-click contract"),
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
