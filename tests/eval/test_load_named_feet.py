"""load_eval_set reads named foot clicks like foot clicks: latest version, same split, not
empty."""

import pytest

from dinkdata.contracts.named_feet import NAMED_FOOT_LABELS
from dinkdata.eval.load import load_eval_set
from tests.eval.bucket import C1, C2, RUN, V1, V2, Bucket


@pytest.fixture
def bucket(tmp_path) -> Bucket:
    b = Bucket(tmp_path / "bucket")
    b.video(V1, C1, "dtl_low", "dev")
    b.video(V2, C2, "diagonal", "dev")
    b.camera(C1, 2, "dtl_low", 2.0)
    b.run_events(V1, (C1, 2))
    return b


def load(bucket: Bucket):
    return load_eval_set(bucket.store, RUN, "dev", None)


def test_the_latest_named_foot_clicks_load_with_their_version(bucket):
    bucket.named_foot_labels(V1, "marti", 1, "dev")
    bucket.named_foot_labels(V1, "marti", 2, "dev")
    named = load(bucket).videos[0].gold_named_feet
    assert named is not None
    assert (named.kind, named.labeller, named.version) == ("named_feet", "marti", 2)
    assert len(named.data) == 6
    assert load(bucket).videos[0].gold_feet is None


def test_a_video_the_run_skipped_gets_its_cameras_latest_calibration(bucket):
    bucket.camera(C2, 1, "diagonal", 3.0)
    bucket.named_foot_labels(V2, "marti", 1, "dev")
    v2 = load(bucket).videos[1]
    assert v2.camera is None
    assert v2.best_camera is not None
    assert v2.best_camera.camera_id == C2


def test_a_video_with_only_named_foot_clicks_is_in_the_set(bucket):
    bucket.named_foot_labels(V2, "marti", 1, "dev")
    es = load(bucket)
    assert [v.video_id for v in es.videos] == [V1, V2]
    assert es.videos[1].gold_named_feet is not None


def test_named_foot_clicks_are_in_the_gold_versions(bucket):
    bucket.named_foot_labels(V1, "marti", 1, "dev")
    assert f"{V1} named_feet marti v1" in load(bucket).gold_versions


def test_named_foot_clicks_from_another_split_are_skipped_and_listed(bucket):
    bucket.named_foot_labels(V1, "marti", 1, "test")
    es = load(bucket)
    assert es.videos[0].gold_named_feet is None
    assert (
        f"Skipped labels/named_feet/{V1}/marti/v1.parquet: its rows are in the test split, "
        "not dev." in es.notes
    )


def test_an_empty_named_foot_label_file_is_skipped_and_listed(bucket):
    path = bucket.store.root / f"labels/named_feet/{V1}/marti/v1.parquet"
    path.parent.mkdir(parents=True)
    NAMED_FOOT_LABELS.write(NAMED_FOOT_LABELS.table([]), path)
    es = load(bucket)
    assert es.videos[0].gold_named_feet is None
    assert f"Skipped labels/named_feet/{V1}/marti/v1.parquet: it has no rows." in es.notes
