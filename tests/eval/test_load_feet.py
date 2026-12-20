"""load_eval_set reads foot clicks like ball clicks: latest version, same split, not empty."""

import pytest

from dinkdata.contracts.feet import FOOT_LABELS
from dinkdata.eval.load import load_eval_set, parse_gold_labellers
from tests.eval.bucket import C1, C2, RUN, V1, V2, Bucket


@pytest.fixture
def bucket(tmp_path) -> Bucket:
    b = Bucket(tmp_path / "bucket")
    b.video(V1, C1, "dtl_low", "dev")
    b.video(V2, C2, "diagonal", "dev")
    b.camera(C1, 2, "dtl_low", 2.0)
    b.run_events(V1, (C1, 2))
    return b


def load(bucket: Bucket, labeller=None):
    return load_eval_set(
        bucket.store, RUN, "dev", parse_gold_labellers([labeller] if labeller else [])
    )


def test_the_latest_foot_clicks_load_with_their_version(bucket):
    bucket.foot_labels(V1, "marti", 1, "dev")
    bucket.foot_labels(V1, "marti", 2, "dev")
    feet = load(bucket).videos[0].gold_feet
    assert feet is not None
    assert (feet.kind, feet.labeller, feet.version) == ("feet", "marti", 2)
    assert len(feet.data) == 6


def test_a_video_with_only_foot_clicks_is_in_the_set(bucket):
    bucket.foot_labels(V2, "marti", 1, "dev")
    es = load(bucket)
    assert [v.video_id for v in es.videos] == [V1, V2]
    assert es.videos[1].gold_feet is not None


def test_foot_clicks_are_in_the_gold_versions(bucket):
    bucket.foot_labels(V1, "marti", 1, "dev")
    assert f"{V1} feet marti v1" in load(bucket).gold_versions


def test_foot_clicks_from_another_split_are_skipped_and_listed(bucket):
    bucket.foot_labels(V1, "marti", 1, "test")
    es = load(bucket)
    assert es.videos[0].gold_feet is None
    assert (
        f"Skipped labels/feet/{V1}/marti/v1.parquet: its rows are in the test split, not dev."
        in es.notes
    )


def test_an_empty_foot_label_file_is_skipped_and_listed(bucket):
    path = bucket.store.root / f"labels/feet/{V1}/marti/v1.parquet"
    path.parent.mkdir(parents=True)
    FOOT_LABELS.write(FOOT_LABELS.table([]), path)
    es = load(bucket)
    assert es.videos[0].gold_feet is None
    assert f"Skipped labels/feet/{V1}/marti/v1.parquet: it has no rows." in es.notes


def test_gold_labeller_picks_whose_foot_clicks_count(bucket):
    bucket.foot_labels(V1, "marti", 1, "dev")
    bucket.foot_labels(V1, "robby", 1, "dev")
    for handle, expected in ((None, "marti"), ("robby", "robby")):
        feet = (load(bucket, handle) if handle else load(bucket)).videos[0].gold_feet
        assert feet is not None
        assert feet.labeller == expected


def test_foot_clicks_have_no_gold_owner_so_the_first_handle_is_used(bucket):
    bucket.foot_labels(V1, "robby", 1, "dev")
    bucket.foot_labels(V1, "marti", 1, "dev")
    es = load(bucket)
    feet = es.videos[0].gold_feet
    assert feet is not None and feet.labeller == "marti"
    assert any(
        note.startswith(f"{V1} feet: used marti, the first of marti, robby.") for note in es.notes
    )
