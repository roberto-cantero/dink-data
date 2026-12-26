"""`dink events compare`: each camera left out in turn, by group of inputs. All made up."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from dinkdata.cli import app
from dinkdata.events.compare import STEPS, Score, compare
from dinkdata.events.train import SpotterConfig, SpotterTrainError
from tests.events.rallies import SERVE_RETURN_THIRD_NET, play
from tests.events.silver import (
    RUN_ID,
    SilverBucket,
    four_player_game,
    four_player_rally,
    record,
    video_id,
)

CAMERAS = ("c_5eed00000000000a", "c_5eed00000000000b", "c_5eed00000000000c")
NETS = CAMERAS[2]
"""The only camera whose rallies have a net touch."""
CONFIG = SpotterConfig(run=RUN_ID, rounds=60)


def quiet(line: str) -> None:
    """Drop a log line."""


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
    """Two games on each camera."""
    bucket = SilverBucket(tmp_path_factory.mktemp("bucket"))
    for n in range(6):
        camera = CAMERAS[n % 3]
        game = four_player_game(n)
        if camera == NETS:
            others = [four_player_rally(700 + n, server) for server in ("p3", "p2", "p4")]
            game = record([play(SERVE_RETURN_THIRD_NET, seconds=4.0), *others])
        bucket.game(video_id(n), game, camera_id=camera)
        bucket.silver(game.silver_for(video_id(n)))
    return bucket.folder


@pytest.fixture(scope="module")
def scores(folder) -> dict[tuple[str, str], Score]:
    return {(r.step, r.camera): r.score for r in compare(folder, CONFIG, log=quiet)}


def test_there_is_a_row_for_each_camera_and_all_of_them_at_each_step(scores):
    assert list(scores) == [(step, c) for step in STEPS for c in (*CAMERAS, "all")]


def test_the_spotter_is_scored_on_a_camera_it_hasnt_seen(scores):
    """Only one camera has net touches. With that one left out nothing teaches them, and a spotter
    that had seen it would find them."""
    assert all(scores[step, NETS].f1("net") == 0 for step in STEPS if step != "rules")
    assert scores["players", CAMERAS[0]].f1("net") is None


def test_all_inputs_find_the_events_and_name_the_hitters_of_a_new_camera(scores):
    for camera in CAMERAS[:2]:
        score = scores["players", camera]
        for kind in ("hit", "bounce"):
            f1 = score.f1(kind)
            assert f1 is not None and f1 > 0.95
        accuracy = score.hitter_accuracy
        assert accuracy is not None and accuracy > 0.95


def test_no_hitter_is_named_before_the_players_are_there(scores):
    assert all(scores[step, "all"].hitter_accuracy is None for step in STEPS[1:-1])


def test_all_cameras_together_count_every_event_once(scores, folder):
    for step in STEPS:
        parts = [scores[step, camera] for camera in CAMERAS]
        whole = scores[step, "all"]
        assert whole.labelled == {
            kind: sum(part.labelled[kind] for part in parts) for kind in ("hit", "bounce", "net")
        }


def test_one_camera_cant_be_left_out(tmp_path):
    bucket = SilverBucket(tmp_path)
    game = four_player_game(0)
    bucket.game(video_id(0), game)
    bucket.silver(game.silver_for(video_id(0)))

    with pytest.raises(SpotterTrainError, match="at least 2 cameras"):
        compare(tmp_path, CONFIG, log=quiet)


def test_dev_isnt_read(tmp_path):
    bucket = SilverBucket(tmp_path)
    for n, split in enumerate(("train", "dev")):
        game = four_player_game(n)
        bucket.game(video_id(n), game, split, camera_id=CAMERAS[n])
        bucket.silver(game.silver_for(video_id(n)))

    with pytest.raises(SpotterTrainError, match="is in the dev split"):
        compare(tmp_path, CONFIG, log=quiet)


def test_dink_events_compare_prints_the_table(tmp_path):
    bucket = SilverBucket(tmp_path)
    for n in range(2):
        game = record([four_player_rally(n, "p1")])
        bucket.game(video_id(n), game, camera_id=CAMERAS[n])
        bucket.silver(game.silver_for(video_id(n)))
    args = ["events", "compare", "--folder", str(tmp_path), "--run", RUN_ID]

    done = CliRunner().invoke(app, args)

    assert done.exit_code == 0, done.output
    header = "| Inputs | Camera left out | Hit F1 | Bounce F1 | Net F1 | Hitter accuracy |"
    assert header in done.output
    lines = [line for line in done.output.splitlines() if line.startswith("| ")]
    assert len(lines) == 1 + len(STEPS) * 3
    assert not (tmp_path / "models").exists()

    refused = CliRunner().invoke(app, [*args[:-1], "other"])
    assert refused.exit_code == 1
    assert "ball.parquet is missing" in refused.output
