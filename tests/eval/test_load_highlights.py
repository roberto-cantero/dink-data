"""What the highlights rows need from the loader: a highlights.json that fits its events.json."""

import pytest

from dinkdata.eval.load import EvalInputError, EvalSet, load_eval_set
from tests.eval.bucket import C1, C2, RUN, V1, V2, Bucket
from tests.eval.clips import ClipSpec, highlights


@pytest.fixture
def bucket(tmp_path) -> Bucket:
    """V1 and V2 are dev videos, and only V1 is in the run. Its rally g1_r1 is 184.47 to
    197.47 s, and g1_r2 starts at 210.47 s."""
    b = Bucket(tmp_path / "bucket")
    b.video(V1, C1, "dtl_low", "dev")
    b.video(V2, C2, "diagonal", "dev")
    b.camera(C1, 1, "dtl_low", 2.0)
    b.run_events(V1, (C1, 1))
    return b


def load(bucket: Bucket) -> EvalSet:
    return load_eval_set(bucket.store, RUN, "dev", None)


def run_highlights(bucket: Bucket, video_id: str, *clips: ClipSpec) -> str:
    path = f"runs/{RUN}/{video_id}/highlights.json"
    bucket.write_json(path, highlights(video_id, *clips).model_dump(mode="json", by_alias=True))
    return path


def test_a_highlights_json_that_fits_its_events_json_loads(bucket):
    run_highlights(bucket, V1, ("g1_r1", 184.0, 198.0))
    assert load(bucket).videos[0].run.highlights is not None


def test_highlights_json_needs_the_events_json_of_its_rallies(bucket):
    path = run_highlights(bucket, V2, ("g1_r1", 184.0, 198.0))
    with pytest.raises(EvalInputError, match=f"{path}: .*no events.json"):
        load(bucket)


def test_a_clip_whose_rally_isnt_in_events_json_stops(bucket):
    path = run_highlights(bucket, V1, ("g1_r9", 184.0, 198.0))
    with pytest.raises(EvalInputError, match=f"{path}: g1_p1_c1: rally g1_r9 is not in game g1"):
        load(bucket)


def test_a_clip_that_breaks_the_clip_rule_against_its_own_rally_stops(bucket):
    path = run_highlights(bucket, V1, ("g1_r1", 184.0, 211.0))
    with pytest.raises(EvalInputError, match=f"{path}: g1_p1_c1: runs into the next serve"):
        load(bucket)
