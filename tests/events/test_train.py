"""`train`: silver labels and ball tracks in, a model file out. Every rally is made up."""

import json
from pathlib import Path

import numpy as np
import pytest

from dinkdata.contracts.ball import BALL
from dinkdata.contracts.candidates import CANDIDATES
from dinkdata.contracts.common import load
from dinkdata.contracts.events import Bounce, Hit
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.tables import column
from dinkdata.events.inputs import INPUT_NAMES, frame_inputs
from dinkdata.events.stage import run_events
from dinkdata.events.train import SpotterConfig, SpotterTrainError, train
from dinkdata.events.trained import KINDS, SpotterModelError, load_spotter
from dinkdata.events.view import CourtView
from dinkdata.events.wrists import Wrists
from tests.events.rallies import Played, write_run
from tests.events.silver import (
    RUN_ID,
    SilverBucket,
    made_up_rally,
    silver_bucket,
    silver_log,
    video_id,
)

GAMES = 24
UNSEEN = (100, 101, 102)
"""Seeds of rallies that aren't in the bucket. The last one ends in the net."""
NEAR = 2
"""Frames a found event may be from the real one, as eval pairs them."""


def quiet(line: str) -> None:
    """Drop a log line."""


@pytest.fixture(scope="module")
def bucket(tmp_path_factory) -> SilverBucket:
    return silver_bucket(tmp_path_factory.mktemp("bucket"), GAMES)


@pytest.fixture(scope="module")
def model(bucket) -> Path:
    return train(bucket.folder, "v1", SpotterConfig(run=RUN_ID), log=quiet)


@pytest.mark.parametrize("seed", UNSEEN)
def test_a_trained_spotter_finds_the_hits_and_bounces_of_a_rally_it_hasnt_seen(
    model, tmp_path, seed
):
    played = made_up_rally(seed)
    folder = write_run(tmp_path / "run", played)

    run_events(folder, played.frames, played.cam, spotter=load_spotter(model), log=quiet)

    events = load(EventLog, folder / "events.json").games[0].rallies[0].events
    hits = [e.frame for e in events if isinstance(e, Hit)]
    bounces = [e.frame for e in events if isinstance(e, Bounce)]
    assert_paired(hits, [frame for frame, _ in played.truth.hits])
    assert_paired(bounces, [frame for frame, _ in played.truth.bounces])


def test_only_a_ball_that_was_seen_or_that_two_curves_meet_at_gets_a_place(model):
    """The ball is lost around every hit. The serve has a flight on one side only, so its place
    would be a guess. The return has one on both sides, and they meet at it."""
    played = made_up_rally(UNSEEN[0])
    view = CourtView(played.cam, (played.cam.image_size.width, played.cam.image_size.height))
    rally = played.log.games[0].rallies[0]

    found = load_spotter(model).spot(
        played.ball, view, Wrists(played.players), [(rally.start_frame, rally.end_frame)]
    )

    serve, returned = (
        next(c for c in found if abs(c.frame - frame) <= NEAR) for frame, _ in played.truth.hits[:2]
    )
    assert serve.xy is None
    assert returned.xy is not None


def test_the_hits_of_a_whole_recording_are_the_ones_the_candidates_get(model):
    """No rally is needed to judge every frame, and `judge` gives the frames it keeps the
    probabilities the trees give them."""
    played = made_up_rally(UNSEEN[0])
    view = CourtView(played.cam, (played.cam.image_size.width, played.cam.image_size.height))
    wrists = Wrists(played.players)
    spotter = load_spotter(model)
    frames = column(played.ball, "frame")

    hits = spotter.hit_probabilities(played.ball, view, wrists)
    found = spotter.spot(played.ball, view, wrists, [(int(frames[0]), int(frames[-1]))])

    np.testing.assert_array_equal(column(hits, "frame"), frames)
    np.testing.assert_array_equal(column(hits, "t"), column(played.ball, "t"))
    inputs = frame_inputs(played.ball, view, wrists).values
    used = [INPUT_NAMES.index(name) for name in spotter.inputs]
    trees = spotter.kinds.predict_proba(inputs[:, used])
    classes = np.asarray(spotter.kinds.classes_, dtype=int).tolist()
    of = {KINDS[k]: trees[:, n] for n, k in enumerate(classes)}
    np.testing.assert_array_equal(column(hits, "p_hit"), of["hit"])
    assert len(found) >= len(played.truth.hits)
    for c in found:
        row = int(np.searchsorted(frames, c.frame))
        assert (c.p_hit, c.p_bounce, c.p_net) == tuple(of[k][row] for k in KINDS[1:])


def assert_paired(found: list[int], real: list[int]) -> None:
    assert len(found) == len(real), (found, real)
    assert all(abs(f - r) <= NEAR for f, r in zip(found, real, strict=True)), (found, real)


def test_one_event_gives_one_candidate_inside_the_rally(model, tmp_path):
    played = made_up_rally(UNSEEN[0])
    folder = write_run(tmp_path / "run", played)
    rally = played.log.games[0].rallies[0]

    run_events(folder, played.frames, played.cam, spotter=load_spotter(model), log=quiet)

    rows = CANDIDATES.rows(CANDIDATES.read(folder / "candidates.parquet"))
    assert all(rally.start_frame <= r.frame <= rally.end_frame for r in rows)
    for frame, _ in [*played.truth.hits, *played.truth.bounces]:
        assert len([r for r in rows if abs(r.frame - frame) <= NEAR]) == 1, frame


QUICK = SpotterConfig(run=RUN_ID, rounds=3)
"""Too few rounds to learn much."""


def record_of(model: Path) -> dict:
    return json.loads((model.parent / "training.json").read_text())


def test_the_same_labels_settings_and_seed_give_the_same_model(bucket):
    first = train(bucket.folder, "v11", QUICK, log=quiet)
    second = train(bucket.folder, "v12", QUICK, log=quiet)
    other = train(bucket.folder, "v13", QUICK.model_copy(update={"seed": 1}), log=quiet)

    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes() != other.read_bytes()


def test_the_record_names_what_made_the_model(tmp_path):
    from importlib.metadata import version

    bucket = silver_bucket(tmp_path, 2)
    record = record_of(train(tmp_path, "v1", QUICK, log=quiet))

    assert record["config"] == QUICK.model_dump()
    assert record["config"]["seed"] == 0
    assert [g["labels"] for g in record["games"]] == [
        f"labels/silver-events/{video_id(n)}/robby/v1.json" for n in range(2)
    ]
    assert {g["camera"] for g in record["games"]} == {f"{bucket.camera_id} v1"}
    assert {g["ball_tracker"] for g in record["games"]} == {"v7"}
    assert record["scikit_learn"] == version("scikit-learn")
    assert record["commit"]


def frames_taught(folder: Path, log: EventLog, played: Played) -> dict[str, int]:
    bucket = SilverBucket(folder)
    bucket.game(video_id(0), played)
    bucket.silver(log)
    return record_of(train(folder, "v1", QUICK, log=quiet))["frames"]


def test_nothing_is_taught_by_a_rally_and_the_10_frames_before_its_serve_away_from_events(tmp_path):
    played = made_up_rally(0)
    log = silver_log(played, video_id(0))
    rally = log.games[0].rallies[0]
    events = [e.frame for e in rally.events]
    empty = [
        f
        for f in range(rally.start_frame - 10, rally.end_frame + 1)
        if min(abs(f - e) for e in events) > NEAR
    ]

    assert frames_taught(tmp_path, log, played) == {
        "nothing": len(empty),
        "hit": len(played.truth.hits),
        "bounce": len(played.truth.bounces),
        "net": 0,
    }


def test_the_frames_before_a_rally_with_no_serve_marked_stay_unknown(tmp_path):
    """Its first mark is a bounce, so the serve could be in those frames."""
    played = made_up_rally(0)
    log = silver_log(played, video_id(0))
    rally = log.games[0].rallies[0]
    served = frames_taught(tmp_path / "served", log, played)
    log.games[0].rallies[0] = rally.model_copy(update={"events": rally.events[1:]})

    unserved = frames_taught(tmp_path / "unserved", log, played)

    # The 8 frames before the serve go, and the serve and the 2 after it now count as nothing.
    assert unserved["nothing"] == served["nothing"] - 8 + 3


def test_the_latest_version_by_robby_is_read_and_unreviewed_rallies_are_left_out(tmp_path):
    bucket = silver_bucket(tmp_path, 2)
    old = tmp_path / "labels/silver-events" / video_id(0) / "robby/v1.json"
    old.write_text("not a game log")
    bucket.silver(silver_log(made_up_rally(0), video_id(0)), version=10)
    bucket.silver(silver_log(made_up_rally(0), video_id(0)), version=9)
    bucket.silver(silver_log(made_up_rally(0), video_id(0)), labeller="marti", version=11)
    bucket.silver(silver_log(made_up_rally(1), video_id(1), reviewed=False), version=2)

    record = record_of(train(tmp_path, "v1", QUICK, log=quiet))

    assert [(g["labels"].partition("/robby/")[2], g["rallies"]) for g in record["games"]] == [
        ("v10.json", 1),
        ("v2.json", 0),
    ]


@pytest.mark.parametrize("split", ["dev", "test"])
def test_a_game_that_isnt_train_stops_the_training_before_its_labels_are_read(tmp_path, split):
    bucket = silver_bucket(tmp_path, 1)
    played = made_up_rally(1)
    bucket.game(video_id(1), played, split)
    bucket.silver(silver_log(played, video_id(1))).write_text("not a game log")

    with pytest.raises(SpotterTrainError, match=f"{video_id(1)} is in the {split} split"):
        train(tmp_path, "v1", QUICK, log=quiet)
    assert not (tmp_path / "models").exists()


def test_gold_and_drafts_never_train(tmp_path):
    """They live in other folders, so a bucket with only those has nothing to learn from."""
    silver_bucket(tmp_path, 1)
    labels = tmp_path / "labels"
    (labels / "silver-events").rename(labels / "gold-events")
    with pytest.raises(SpotterTrainError, match="has no labels"):
        train(tmp_path, "v1", QUICK, log=quiet)
    (labels / "gold-events").rename(labels / "silver-drafts")
    with pytest.raises(SpotterTrainError, match="has no labels"):
        train(tmp_path, "v1", QUICK, log=quiet)


def test_a_game_that_isnt_in_the_catalog_is_refused(tmp_path):
    bucket = silver_bucket(tmp_path, 1)
    bucket.silver(silver_log(made_up_rally(1), video_id(1)))
    with pytest.raises(SpotterTrainError, match="not in the catalog"):
        train(tmp_path, "v1", QUICK, log=quiet)


def test_labels_from_another_copy_of_the_video_are_refused(tmp_path):
    bucket = SilverBucket(tmp_path)
    played = made_up_rally(0)
    bucket.game(video_id(0), played)
    log = silver_log(played, video_id(0))
    rally = log.games[0].rallies[0]
    hit = rally.events[1]
    rally.events[1] = hit.model_copy(update={"t": hit.t + 1 / 60})
    bucket.silver(log)
    with pytest.raises(SpotterTrainError, match="doesn't match the times"):
        train(tmp_path, "v1", QUICK, log=quiet)


def test_a_game_without_its_ball_in_the_run_is_refused(tmp_path):
    silver_bucket(tmp_path, 1)
    with pytest.raises(SpotterTrainError, match=r"ball.parquet is missing"):
        train(tmp_path, "v1", QUICK.model_copy(update={"run": "other"}), log=quiet)


def test_labels_with_no_reviewed_rally_are_refused(tmp_path):
    bucket = SilverBucket(tmp_path)
    played = made_up_rally(0)
    bucket.game(video_id(0), played)
    bucket.silver(silver_log(played, video_id(0), reviewed=False))
    with pytest.raises(SpotterTrainError, match="reviewed rallies"):
        train(tmp_path, "v1", QUICK, log=quiet)


def test_a_finished_version_is_never_replaced(tmp_path):
    silver_bucket(tmp_path, 1)
    model = train(tmp_path, "v1", QUICK, log=quiet)
    before = model.read_bytes()
    with pytest.raises(SpotterTrainError, match="never replaced"):
        train(tmp_path, "v1", QUICK.model_copy(update={"seed": 1}), log=quiet)
    assert model.read_bytes() == before


def test_a_training_that_stops_while_it_writes_can_start_again(tmp_path, monkeypatch):
    silver_bucket(tmp_path, 1)
    write = Path.write_bytes

    def stop_halfway(path: Path, data: bytes) -> int:
        write(path, data[:100])
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "write_bytes", stop_halfway)
    with pytest.raises(KeyboardInterrupt):
        train(tmp_path, "v1", QUICK, log=quiet)
    with pytest.raises(SpotterModelError, match="is missing"):
        load_spotter(tmp_path / "models/spotter/v1/model.pkl")
    monkeypatch.undo()
    load_spotter(train(tmp_path, "v1", QUICK, log=quiet))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"scikit_learn": "1.0.0"}, "was made with scikit-learn 1.0.0, and this install has"),
        ({"inputs": ["kick"]}, "was trained on other inputs"),
    ],
)
def test_a_model_from_another_version_is_refused_before_it_is_opened(tmp_path, change, message):
    silver_bucket(tmp_path, 1)
    model = train(tmp_path, "v1", QUICK, log=quiet)
    record = model.parent / "training.json"
    record.write_text(json.dumps(record_of(model) | change))
    model.write_bytes(b"not a pickle")
    with pytest.raises(SpotterModelError, match=message):
        load_spotter(model)


def test_dink_events_train_writes_a_model_and_explains_a_refusal(tmp_path):
    from typer.testing import CliRunner

    from dinkdata.cli import app

    silver_bucket(tmp_path, 2)
    args = ["events", "train", "--folder", str(tmp_path), "--run", RUN_ID]
    done = CliRunner().invoke(app, [*args, "--version", "v1"])
    assert done.exit_code == 0, done.output
    assert (tmp_path / "models/spotter/v1/model.pkl").exists()
    assert "r2:dinkdata/models/spotter/v1" in done.output
    for version, message in (("v1", "never replaced"), ("best", "such as v1")):
        refused = CliRunner().invoke(app, [*args, "--version", version])
        assert refused.exit_code == 1
        assert message in refused.output


def test_a_ball_track_of_a_few_frames_gives_no_candidates(model, tmp_path):
    """Fewer rows than the spotter looks at on each side, and none of them in the rally."""
    played = made_up_rally(UNSEEN[0])
    folder = write_run(tmp_path / "run", played)
    BALL.write(played.ball.slice(0, 5), folder / "ball.parquet")

    run_events(folder, played.frames, played.cam, spotter=load_spotter(model), log=quiet)

    assert len(CANDIDATES.read(folder / "candidates.parquet")) == 0
