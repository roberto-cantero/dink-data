"""What the stat rows need from the loader: dev gold for the baseline, and a usable stats.json."""

import pytest

from dinkdata.contracts.game_log import EventLog
from dinkdata.eval.load import EvalInputError, EvalSet, load_eval_set, parse_gold_labellers
from dinkdata.eval.match import TimeSpan
from dinkdata.stats.compute import compute_stats
from tests.eval.bucket import C1, C2, C3, RUN, V1, V2, V3, Bucket, events
from tests.eval.event_logs import eval_set, video
from tests.stats.logs import game_log, hit, rally


@pytest.fixture
def bucket(tmp_path) -> Bucket:
    """V1 and V2 are dev videos with gold, and only V1 is in the run. V3 is the test video."""
    b = Bucket(tmp_path / "bucket")
    b.video(V1, C1, "dtl_low", "dev")
    b.video(V2, C2, "diagonal", "dev")
    b.video(V3, C3, "dtl_high", "test")
    b.camera(C1, 1, "dtl_low", 2.0)
    b.camera(C1, 2, "dtl_low", 2.0)
    b.camera(C2, 1, "diagonal", 3.0)
    b.camera(C3, 1, "dtl_high", 3.0)
    b.run_events(V1, (C1, 1))
    b.run_events(V3, (C3, 1))
    for video_id in (V1, V2, V3):
        b.gold_events(video_id, "robby", 1)
    return b


def load(bucket: Bucket, split: str = "test", labeller: str | None = None) -> EvalSet:
    return load_eval_set(
        bucket.store, RUN, split, parse_gold_labellers([labeller] if labeller else [])
    )


def run_stats(bucket: Bucket, video_id: str, of: str | None = None) -> str:
    log = EventLog.model_validate(events(of or video_id, None))
    path = f"runs/{RUN}/{video_id}/stats.json"
    bucket.write_json(path, compute_stats(log, RUN).model_dump(mode="json", by_alias=True))
    return path


def test_scoring_test_also_loads_the_dev_gold(bucket):
    es = load(bucket)
    assert [v.video_id for v in es.videos] == [V3]
    assert [v.video_id for v in es.baseline_videos] == [V1, V2]
    # The run's calibration, then the camera's latest for the video the run skipped.
    cameras = [v.best_camera for v in es.baseline_videos]
    assert [(c.camera_id, c.version) for c in cameras if c] == [(C1, 1), (C2, 1)]


def test_the_baseline_gold_is_listed_as_its_own_kind(bucket):
    assert load(bucket).gold_versions == (
        f"{V3} gold-events robby v1; "
        f"{V1} baseline-gold-events robby v1; {V2} baseline-gold-events robby v1"
    )


def test_scoring_dev_loads_no_other_gold(bucket):
    es = load(bucket, "dev")
    assert [v.video_id for v in es.videos] == [V1, V2]
    assert es.baseline_videos == []


def test_train_gold_never_joins_the_baseline(bucket):
    bucket.video("v_5eed00000000e1fd", C1, "dtl_low", "train")
    bucket.gold_events("v_5eed00000000e1fd", "robby", 1)
    assert [v.video_id for v in load(bucket).baseline_videos] == [V1, V2]


def test_gold_labeller_also_picks_the_baseline_gold(bucket):
    bucket.gold_events(V1, "marti", 1)
    es = load(bucket, labeller="marti")
    assert [v.video_id for v in es.baseline_videos] == [V1]
    assert f"{V2} has no gold-events from marti." in es.notes


def test_an_invalid_dev_gold_file_stops_with_its_path(bucket):
    bucket.write_json(f"labels/gold-events/{V2}/robby/v2.json", {})
    with pytest.raises(EvalInputError, match=f"labels/gold-events/{V2}/robby/v2.json"):
        load(bucket)


def test_stats_json_needs_the_events_json_that_times_its_games(bucket):
    path = run_stats(bucket, V2)
    with pytest.raises(EvalInputError, match=f"{path}: .*no events.json"):
        load(bucket, "dev")


def test_stats_json_for_another_video_stops(bucket):
    path = run_stats(bucket, V1, of=V2)
    with pytest.raises(EvalInputError, match=f"{path}: .*{V2}"):
        load(bucket, "dev")


def test_a_matching_stats_json_loads(bucket):
    run_stats(bucket, V1)
    assert load(bucket, "dev").videos[0].run.stats is not None


# Unfinished gold games. The example's only game has the rallies g1_r1 and g1_r2.


def unfinished_note(video_id: str) -> str:
    return (
        f"{video_id} g1 has unfinished event gold. "
        "The event, attribution, bounce, stat, baseline and coverage rows leave it out."
    )


def test_finished_gold_has_no_note(bucket):
    assert not any("unfinished" in note for note in load(bucket).notes)


def test_scoring_dev_lists_a_video_with_no_finished_game_as_its_own_kind(bucket):
    bucket.gold_events(V2, "robby", 2, unreviewed=["g1_r2"])
    es = load(bucket, "dev")
    assert es.gold_versions == f"{V1} gold-events robby v1; {V2} unfinished-gold-events robby v2"
    assert es.notes.count(unfinished_note(V2)) == 1
    assert unfinished_note(V1) not in es.notes


def test_scoring_test_lists_unfinished_baseline_gold_as_its_own_kind(bucket):
    bucket.gold_events(V2, "robby", 2, unreviewed=["g1_r2"])
    es = load(bucket)
    assert es.gold_versions == (
        f"{V3} gold-events robby v1; {V1} baseline-gold-events robby v1; "
        f"{V2} baseline-unfinished-gold-events robby v2"
    )
    assert es.notes.count(unfinished_note(V2)) == 1


def test_a_video_with_one_finished_game_keeps_its_kind():
    done = rally(hit("p1", 1))
    one_left = video(1, game_log([done], [done]), None, unreviewed=["g2_r1"])
    assert eval_set(one_left).gold_versions == "v_5eed00000000e001 gold-events robby v1"


def test_the_rally_rows_fall_back_to_rally_gold_for_an_unfinished_game(bucket):
    bucket.gold_events(V1, "robby", 2, unreviewed=["g1_r1"])
    bucket.gold_rallies(V1, "robby", 1)
    v1 = load(bucket, "dev").videos[0]
    assert v1.event_gold_spans == []
    # The spans in the rallies.json example.
    assert v1.rally_gold_spans == [TimeSpan(121.03, 598.76), TimeSpan(1798.6, 1845.37)]
