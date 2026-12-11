"""Which calibration maps a video's gold: the run's, or else the camera's latest."""

import pytest

from dinkdata.eval.calibration import score_calibration
from dinkdata.eval.load import EvalInputError, EvalSet, VideoInputs, load_eval_set
from tests.eval.bucket import C1, C2, RUN, V1, V2, Bucket


@pytest.fixture
def bucket(tmp_path) -> Bucket:
    """V1 is in the run. V2 has gold only."""
    b = Bucket(tmp_path / "bucket")
    b.video(V1, C1, "dtl_low", "dev")
    b.video(V2, C2, "diagonal", "dev")
    b.camera(C1, 1, "dtl_low", 2.0)
    b.camera(C1, 2, "dtl_low", 9.0)
    b.run_events(V1, (C1, 1))
    b.gold_events(V1, "robby", 1)
    b.gold_events(V2, "robby", 1)
    return b


def load(bucket: Bucket) -> EvalSet:
    return load_eval_set(bucket.store, RUN, "dev", None)


def version(video: VideoInputs) -> int | None:
    return None if video.best_camera is None else video.best_camera.version


def test_the_runs_calibration_wins_over_a_later_one(bucket):
    assert version(load(bucket).videos[0]) == 1


def test_a_gold_video_without_events_json_uses_the_latest(bucket):
    # 10 sorts before 9 as text. v11 is a half-finished save with no camera.json.
    bucket.camera(C2, 9, "diagonal", 3.0)
    bucket.camera(C2, 10, "diagonal", 4.0)
    bucket.write_json(f"cameras/{C2}/v11/clicks.json", {})
    es = load(bucket)
    assert version(es.videos[1]) == 10
    assert es.videos[1].camera is None
    rows = [r for r in score_calibration(es) if r.metric == "held_back_error_px"]
    assert [(r.setup, r.value, r.n) for r in rows] == [
        ("all", 2.0, 1),
        ("dtl_low", 2.0, 1),
    ]


def test_a_camera_without_a_calibration_gives_none(bucket):
    assert version(load(bucket).videos[1]) is None


def test_a_latest_calibration_saved_under_the_wrong_camera_stops(bucket):
    bucket.camera(C2, 1, "diagonal", 3.0)
    root = bucket.store.root / "cameras" / C2
    (root / "v1").rename(root / "v2")
    with pytest.raises(EvalInputError, match=f"cameras/{C2}/v2/camera.json: is {C2} v1"):
        load(bucket)
