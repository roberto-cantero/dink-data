"""load_eval_set: every input of one eval, read and validated up front."""

from datetime import UTC, datetime

import pytest

from dinkdata.contracts.ball import BALL_LABELS
from dinkdata.eval.load import EvalInputError, load_eval_set, parse_gold_labellers
from dinkdata.eval.match import TimeSpan
from tests.contracts.examples import example
from tests.eval.bucket import C1, C2, C3, RUN, V1, V2, V3, V4, Bucket


@pytest.fixture
def bucket(tmp_path) -> Bucket:
    b = Bucket(tmp_path / "bucket")
    b.video(V1, C1, "dtl_low", "dev")
    b.video(V2, C2, "diagonal", "dev")
    b.video(V3, C1, "dtl_low", "test")
    b.camera(C1, 2, "dtl_low", 2.0)
    b.camera(C2, 1, "diagonal", 3.0)
    b.run_events(V1, (C1, 2))
    b.run_events(V2, (C2, 1))
    return b


def load(bucket: Bucket, split="dev", labeller=None):
    return load_eval_set(
        bucket.store, RUN, split, parse_gold_labellers([labeller] if labeller else [])
    )


def test_train_is_refused(bucket):
    with pytest.raises(ValueError, match="train"):
        load(bucket, "train")


def test_videos_come_from_the_catalog_split(bucket):
    bucket.run_events(V3, (C1, 2))
    es = load(bucket)
    assert [v.video_id for v in es.videos] == [V1, V2]
    assert [v.setup for v in es.videos] == ["dtl_low", "diagonal"]
    assert f"Skipped {V3}: it is in the test split, not dev." in es.notes
    assert [v.video_id for v in load(bucket, "test").videos] == [V3]


def test_a_run_video_missing_from_the_catalog_is_skipped(bucket):
    bucket.run_events("v_5eed00000000e1ff", None)
    assert "Skipped v_5eed00000000e1ff: it isn't in the catalog." in load(bucket).notes


def test_a_video_with_gold_but_no_run_folder_is_in_the_set_with_no_run_files(bucket):
    bucket.video("v_5eed00000000e104", C1, "dtl_low", "dev")
    bucket.gold_rallies("v_5eed00000000e104", "marti", 1)
    video = load(bucket).videos[-1]
    assert video.video_id == "v_5eed00000000e104"
    assert video.run.events is None
    assert video.camera is None


def test_the_run_files_and_the_calibration_load(bucket):
    v1 = load(bucket).videos[0]
    assert v1.run.events is not None and v1.run.events.video_id == V1
    assert v1.run.stats is None and v1.run.ball is None and v1.run.highlights is None
    assert v1.camera is not None and (v1.camera.camera_id, v1.camera.version) == (C1, 2)


def test_the_calibrations_clicks_load_beside_it(bucket):
    bucket.write_json(f"cameras/{C1}/v2/clicks.json", clicks_json(C1, 2))
    v1, v2 = load(bucket).videos
    assert v1.camera_clicks is not None
    assert (v1.camera_clicks.camera_id, v1.camera_clicks.version) == (C1, 2)
    assert v2.camera_clicks is None


def test_clicks_of_another_version_stop(bucket):
    bucket.write_json(f"cameras/{C1}/v2/clicks.json", clicks_json(C1, 3))
    with pytest.raises(EvalInputError, match=f"is {C1} v3"):
        load(bucket)


def clicks_json(camera_id: str, version: int) -> dict:
    return example("camera_clicks") | {"camera_id": camera_id, "version": version}


def test_the_latest_gold_version_is_used_and_listed(bucket):
    bucket.gold_events(V1, "robby", 1)
    bucket.gold_events(V1, "robby", 3)
    bucket.gold_rallies(V1, "robby", 2)
    es = load(bucket)
    gold = es.videos[0].gold_events
    assert gold is not None and (gold.labeller, gold.version) == ("robby", 3)
    assert es.gold_versions == f"{V1} gold-events robby v3; {V1} gold-rallies robby v2"


def test_without_the_owners_file_two_labellers_take_the_first_handle_with_a_note(bucket):
    bucket.gold_rallies(V1, "robby", 1)
    bucket.gold_rallies(V1, "alice", 2)
    es = load(bucket)
    rallies = es.videos[0].gold_rallies
    assert rallies is not None and (rallies.labeller, rallies.version) == ("alice", 2)
    assert (
        f"{V1} gold-rallies: used alice, the first of alice, robby. "
        "Pass --gold-labeller to choose." in es.notes
    )


def test_gold_labeller_picks_one_and_notes_videos_without_it(bucket):
    bucket.gold_rallies(V1, "robby", 1)
    bucket.gold_rallies(V1, "marti", 2)
    bucket.gold_rallies(V2, "marti", 1)
    es = load(bucket, labeller="robby")
    v1, v2 = es.videos
    assert v1.gold_rallies is not None and v1.gold_rallies.labeller == "robby"
    assert v2.gold_rallies is None
    assert f"{V2} has no gold-rallies from robby." in es.notes


def test_ball_labels_from_another_split_are_skipped_and_listed(bucket):
    bucket.ball_labels(V1, "robby", 1, "train")
    bucket.ball_labels(V2, "robby", 1, "dev")
    es = load(bucket)
    assert es.videos[0].gold_ball is None
    assert es.videos[1].gold_ball is not None
    assert (
        f"Skipped labels/ball/{V1}/robby/v1.parquet: its rows are in the train split, not dev."
        in es.notes
    )


def test_gold_game_spans(bucket):
    bucket.gold_events(V1, "robby", 1)
    bucket.gold_rallies(V2, "marti", 1)
    v1, v2 = load(bucket).videos
    assert v1.event_gold_spans == [TimeSpan(180.47, 223.8)]
    assert v1.rally_gold_spans == [TimeSpan(180.47, 223.8)]
    assert v2.event_gold_spans == []
    assert v2.rally_gold_spans == [TimeSpan(121.03, 598.76), TimeSpan(1798.6, 1845.37)]


def test_an_invalid_run_file_stops_with_its_path(bucket):
    bucket.write_json(f"runs/{RUN}/{V1}/events.json", {"schema": "dinkdata.events/v3"})
    with pytest.raises(EvalInputError, match=f"runs/{RUN}/{V1}/events.json") as error:
        load(bucket)
    assert "validation error" in str(error.value)


def test_an_invalid_parquet_run_file_stops_with_its_path(bucket):
    (bucket.store.root / f"runs/{RUN}/{V1}/ball.parquet").write_bytes(b"not parquet")
    with pytest.raises(EvalInputError, match=f"runs/{RUN}/{V1}/ball.parquet"):
        load(bucket)


def test_an_invalid_gold_file_stops_with_its_path(bucket):
    bucket.write_json(f"labels/gold-rallies/{V1}/marti/v1.json", {"games": []})
    with pytest.raises(EvalInputError, match=f"labels/gold-rallies/{V1}/marti/v1.json"):
        load(bucket)


def test_gold_for_another_video_stops(bucket):
    bucket.gold_rallies(V2, "marti", 1)
    (bucket.store.root / f"labels/gold-rallies/{V1}/marti").mkdir(parents=True)
    (bucket.store.root / f"labels/gold-rallies/{V2}/marti/v1.json").rename(
        bucket.store.root / f"labels/gold-rallies/{V1}/marti/v1.json"
    )
    with pytest.raises(EvalInputError, match=f"is for {V2}"):
        load(bucket)


def test_a_missing_calibration_stops(bucket):
    bucket.run_events(V1, (C1, 9))
    with pytest.raises(EvalInputError, match=f"cameras/{C1}/v9/camera.json"):
        load(bucket)


def test_a_missing_run_or_catalog_stops(bucket, tmp_path):
    with pytest.raises(EvalInputError, match="runs/r_other/"):
        load_eval_set(bucket.store, "r_other", "dev", None)
    with pytest.raises(EvalInputError, match="catalog/catalog.parquet"):
        load_eval_set(Bucket(tmp_path / "empty").store, RUN, "dev", None)


def test_rows_carry_the_context(bucket):
    when = datetime(2026, 12, 5, 10, tzinfo=UTC)
    es = load_eval_set(bucket.store, RUN, "dev", None, eval_commit="abc1234", evaluated_at=when)
    row = es.row("calibration", "held_back_error_px", "all", value=2.0, lo=2.0, hi=2.0, n=1)
    assert (row.run_id, row.split, row.eval_commit, row.evaluated_at) == (
        RUN,
        "dev",
        "abc1234",
        when,
    )
    skipped = es.row("players", "foot_error_ft", "all", status="not_measured", reason="later")
    assert skipped.value is None and skipped.n == 0


def test_an_invalid_row_names_its_metric(bucket):
    es = load(bucket)
    with pytest.raises(ValueError, match="calibration held_back_error_px all: "):
        es.row("calibration", "held_back_error_px", "all", value=5.0, lo=1.0, hi=2.0, n=1)


def test_an_empty_ball_label_file_is_skipped_and_listed(bucket):
    path = bucket.store.root / f"labels/ball/{V1}/robby/v1.parquet"
    path.parent.mkdir(parents=True)
    BALL_LABELS.write(BALL_LABELS.table([]), path)
    es = load(bucket)
    assert es.videos[0].gold_ball is None
    assert f"Skipped labels/ball/{V1}/robby/v1.parquet: it has no rows." in es.notes


def test_a_labeller_folder_without_a_version_file_does_not_count(bucket):
    bucket.gold_rallies(V1, "marti", 2)
    bucket.write_json(f"labels/gold-rallies/{V1}/alice/notes.json", {})
    es = load(bucket)
    rallies = es.videos[0].gold_rallies
    assert rallies is not None and rallies.labeller == "marti"
    assert not any("first of" in note for note in es.notes)
    assert f"{V1} has no gold-rallies from alice." in load(bucket, labeller="alice").notes


def test_gold_for_a_video_missing_from_the_catalog_is_listed(bucket):
    bucket.gold_rallies("v_5eed00000000e1fe", "marti", 1)
    bucket.gold_events("v_5eed00000000e1fe", "marti", 1)
    notes = load(bucket).notes
    assert notes.count("Skipped gold for v_5eed00000000e1fe: it isn't in the catalog.") == 1


def test_without_a_run_calibration_the_fallback_is_the_cameras_latest(bucket):
    bucket.camera(C1, 9, "dtl_low", 2.0)
    bucket.camera(C1, 10, "dtl_low", 2.0)
    bucket.write_json(f"cameras/{C1}/v11/clicks.json", {})
    bucket.run_events(V1, None)
    bucket.ball_labels(V1, "robby", 1, "dev")
    v1, v2 = load(bucket).videos
    assert v1.camera is None
    assert v1.fallback_camera is not None and v1.fallback_camera.version == 10
    assert v1.best_camera is v1.fallback_camera
    assert v2.camera is not None and v2.fallback_camera is None
    assert v2.best_camera is v2.camera


def test_a_gold_video_the_run_skipped_gets_the_fallback_calibration(bucket):
    (bucket.store.root / f"runs/{RUN}/{V1}/events.json").unlink()
    bucket.gold_events(V1, "marti", 1)
    v1 = load(bucket).videos[0]
    assert v1.run.events is None
    assert v1.fallback_camera is not None and v1.fallback_camera.version == 2


def test_a_camera_without_a_calibration_has_no_fallback(bucket):
    bucket.video(V4, C3, None, "dev")
    bucket.run_events(V4, None)
    bucket.ball_labels(V4, "robby", 1, "dev")
    v4 = load(bucket).videos[-1]
    assert v4.video_id == V4
    assert v4.best_camera is None


def test_an_invalid_fallback_calibration_stops_with_its_path(bucket):
    bucket.run_events(V1, None)
    bucket.ball_labels(V1, "robby", 1, "dev")
    bucket.write_json(f"cameras/{C1}/v3/camera.json", {})
    with pytest.raises(EvalInputError, match=f"cameras/{C1}/v3/camera.json"):
        load(bucket)


def test_a_fallback_calibration_for_another_camera_stops(bucket):
    bucket.run_events(V1, None)
    bucket.ball_labels(V1, "robby", 1, "dev")
    wrong = example("camera") | {"camera_id": C2, "version": 3}
    bucket.write_json(f"cameras/{C1}/v3/camera.json", wrong)
    with pytest.raises(EvalInputError, match=f"cameras/{C1}/v3/camera.json: is {C2} v3"):
        load(bucket)


def test_a_video_without_ball_or_event_gold_never_reads_the_fallback(bucket):
    bucket.run_events(V1, None)
    bucket.gold_rallies(V1, "marti", 1)
    bucket.write_json(f"cameras/{C1}/v3/camera.json", {})
    assert load(bucket).videos[0].fallback_camera is None


def test_videos_on_one_camera_read_its_fallback_once(bucket, monkeypatch):
    bucket.video(V4, C1, "dtl_low", "dev")
    for video_id in (V1, V4):
        bucket.run_events(video_id, None)
        bucket.ball_labels(video_id, "robby", 1, "dev")
    listed, files = [], bucket.store.files
    monkeypatch.setattr(bucket.store, "files", lambda f: listed.append(f) or files(f))
    es = load(bucket)
    assert [v.fallback_camera is not None for v in es.videos] == [True, False, True]
    assert listed.count(f"cameras/{C1}") == 1


def test_the_fallback_comes_from_the_court_lookup(bucket, monkeypatch):
    import dinkdata.eval.load as eval_load

    bucket.run_events(V1, None)
    bucket.ball_labels(V1, "robby", 1, "dev")
    asked, lookup = [], eval_load.latest_calibration
    monkeypatch.setattr(
        eval_load, "latest_calibration", lambda s, c: asked.append(c) or lookup(s, c)
    )
    assert load(bucket).videos[0].fallback_camera is not None
    assert asked == [C1]


def test_the_gold_owner_wins_over_a_labeller_that_sorts_first(bucket):
    bucket.gold_events(V1, "marti", 15)
    bucket.gold_events(V1, "robby", 3)
    es = load(bucket)
    events = es.videos[0].gold_events
    assert events is not None and (events.labeller, events.version) == ("robby", 3)
    assert f"{V1} gold-events: used robby, the gold owner, of marti, robby." in es.notes


def test_a_per_kind_gold_labeller_overrides_only_that_kind(bucket):
    bucket.gold_events(V1, "marti", 15)
    bucket.gold_events(V1, "robby", 3)
    bucket.gold_rallies(V1, "alice", 2)
    bucket.gold_rallies(V1, "robby", 1)
    v1 = load_eval_set(bucket.store, RUN, "dev", {"gold-events": "marti"}).videos[0]
    assert v1.gold_events is not None and v1.gold_events.labeller == "marti"
    assert v1.gold_rallies is not None and v1.gold_rallies.labeller == "alice"


def test_a_gold_labeller_choice_between_two_labellers_is_noted(bucket):
    bucket.gold_events(V1, "marti", 15)
    bucket.gold_events(V1, "robby", 3)
    es = load_eval_set(bucket.store, RUN, "dev", {"gold-events": "marti"})
    assert f"{V1} gold-events: used marti, from --gold-labeller, of marti, robby." in es.notes
