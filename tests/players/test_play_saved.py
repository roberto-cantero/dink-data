"""Training the final rally model, saving it and loading it again (#340). Every game is made up."""

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from dinkdata.cli import app
from dinkdata.players.play_model import CHOSEN, SETTINGS, PlayConfig
from dinkdata.players.play_saved import MODELS, PlayModelError, load_play, save_play
from dinkdata.players.play_train import PlayTrainError, fit, read_clips, read_games, train
from tests.events.silver import RUN_ID, video_id
from tests.players.play_hit_files import CLIPS, write_hits

SMALL = PlayConfig(windows=(1.0,), rounds=5, leaf_moments=5, at_least=0.7, join_s=2.0)


def quiet(_: str) -> None:
    pass


@pytest.fixture
def hits(tmp_path) -> Path:
    for n in range(2):
        write_hits(tmp_path / "hits", n, taught=1 - n)
    return tmp_path / "hits"


def test_the_chosen_settings_are_the_ones_posted_before_dev_was_scored():
    assert CHOSEN in SETTINGS
    assert (CHOSEN.windows, CHOSEN.rounds, CHOSEN.leaves) == ((1.0, 3.0, 8.0), 300, 15)
    assert (CHOSEN.at_least, CHOSEN.join_s) == (0.7, 2.0)


def test_a_loaded_model_judges_as_the_trained_one(bucket, hits):
    games = read_games(bucket.folder, RUN_ID, CLIPS, hits, log=quiet)
    path = train(bucket.folder, "v1", RUN_ID, CLIPS, hits, SMALL, log=quiet)
    assert path == bucket.folder / MODELS / "v1" / "model.pkl"
    loaded, made = load_play(path), fit(games, SMALL)
    assert loaded.config == SMALL
    for game in games:
        inputs = game.inputs(SMALL.windows)
        assert np.array_equal(loaded.trees.judge(inputs), made.trees.judge(inputs))
        assert loaded.play(inputs) == made.play(inputs)


def test_the_record_names_the_labels_and_the_spotters_behind_the_model(bucket, hits):
    from tests.events.silver import four_player_game

    bucket.silver(four_player_game(1).silver_for(video_id(1)), version=2)
    clips = {video_id(0): [(0.5, 2.5)], video_id(1): []}
    path = train(bucket.folder, "v1", RUN_ID, clips, hits, SMALL, log=quiet)
    record = json.loads(path.with_name("training.json").read_text())
    assert record["run"] == RUN_ID
    assert record["config"]["at_least"] == 0.7
    first, second = record["games"]
    assert first["labels"].endswith("/v1.json") and second["labels"].endswith("/v2.json")
    assert first["camera"] == f"c_{0:016x} v1"
    assert first["ball_tracker"] == second["ball_tracker"] == "v7"
    assert first["clips"] == [[0.5, 2.5]]
    assert (first["rallies"], second["rallies"]) == (4, 4)
    assert first["hits"]["games"] == [{"video_id": video_id(1), "camera": f"c_{1:016x} v1"}]


def test_a_finished_version_is_never_replaced(bucket, hits):
    path = train(bucket.folder, "v1", RUN_ID, CLIPS, hits, SMALL, log=quiet)
    before = path.read_bytes()
    with pytest.raises(PlayTrainError, match="never replaced"):
        train(bucket.folder, "v1", RUN_ID, CLIPS, hits, SMALL, log=quiet)
    assert path.read_bytes() == before


def change(path: Path, **fields) -> None:
    record = path.with_name("training.json")
    record.write_text(json.dumps(json.loads(record.read_text()) | fields))


@pytest.mark.parametrize(
    ("fields", "says"),
    [
        ({"scikit_learn": "0.1"}, "scikit-learn 0.1"),
        ({"inputs": ["another"], "used": ["another"]}, "other inputs"),
    ],
)
def test_a_model_this_install_cannot_use_is_refused_before_it_is_opened(
    bucket,
    hits,
    fields,
    says,
):
    path = train(bucket.folder, "v1", RUN_ID, CLIPS, hits, SMALL, log=quiet)
    path.write_bytes(b"not a pickle")
    change(path, **fields)
    with pytest.raises(PlayModelError, match=says):
        load_play(path)


def without(record: dict, key: str) -> dict:
    return {name: value for name, value in record.items() if name != key}


@pytest.mark.parametrize(
    "broken",
    [
        lambda record: "{",
        lambda record: "[]",
        lambda record: json.dumps(without(record, "config")),
        lambda record: json.dumps(without(record, "inputs")),
        lambda record: json.dumps(without(record, "used")),
        lambda record: json.dumps(record | {"config": without(record["config"], "windows")}),
        lambda record: json.dumps(record | {"config": record["config"] | {"another": 1}}),
        lambda record: json.dumps(record | {"used": ["another"]}),
    ],
)
def test_a_broken_record_is_refused_before_the_model_is_opened(bucket, hits, broken):
    path = train(bucket.folder, "v1", RUN_ID, CLIPS, hits, SMALL, log=quiet)
    path.write_bytes(b"not a pickle")
    record = path.with_name("training.json")
    record.write_text(broken(json.loads(record.read_text())))
    with pytest.raises(PlayModelError, match="training.json is broken.*dink rallies train"):
        load_play(path)


@pytest.mark.parametrize("name", ["model.pkl", "training.json"])
def test_a_model_without_one_of_its_files_is_refused(bucket, hits, name):
    path = train(bucket.folder, "v1", RUN_ID, CLIPS, hits, SMALL, log=quiet)
    path.with_name(name).unlink()
    with pytest.raises(PlayModelError, match="is missing"):
        load_play(path)


def test_saving_leaves_no_half_written_model(bucket, hits):
    games = read_games(bucket.folder, RUN_ID, CLIPS, hits, log=quiet)
    path = save_play(fit(games, SMALL), {}, bucket.folder / "somewhere")
    assert sorted(p.name for p in path.parent.iterdir()) == ["model.pkl", "training.json"]


def test_clips_are_read_as_times_of_each_video(tmp_path):
    path = tmp_path / "clips.json"
    path.write_text(json.dumps({video_id(0): [[1.0, 3.0]], video_id(1): []}))
    assert read_clips(path) == {video_id(0): [(1.0, 3.0)], video_id(1): []}


@pytest.mark.parametrize(
    "wrong", [[], {"v": [[3.0, 1.0]]}, {"v": [[1.0]]}, {"v": 2}, {"v": [["a", 2]]}]
)
def test_clips_of_another_shape_are_refused(tmp_path, wrong):
    path = tmp_path / "clips.json"
    path.write_text(json.dumps(wrong))
    with pytest.raises(PlayTrainError, match="clips"):
        read_clips(path)


def test_dink_rallies_train_writes_a_model_and_explains_a_refusal(bucket, hits, tmp_path):
    clips = tmp_path / "clips.json"
    clips.write_text(json.dumps(CLIPS))
    args = ["rallies", "train", "--run", RUN_ID, "--folder", str(bucket.folder)]
    args += ["--hits", str(hits), "--clips", str(clips)]
    done = CliRunner().invoke(app, [*args, "--version", "v1"])
    assert done.exit_code == 0, done.output
    assert "r2:dinkdata/models/rallies/v1 --immutable" in done.output
    assert load_play(bucket.folder / MODELS / "v1" / "model.pkl").config == CHOSEN
    again = CliRunner().invoke(app, [*args, "--version", "v1"])
    assert again.exit_code == 1 and "never replaced" in again.output
    wrong = CliRunner().invoke(app, [*args, "--version", "best"])
    assert wrong.exit_code == 1 and "such as v1" in wrong.output
