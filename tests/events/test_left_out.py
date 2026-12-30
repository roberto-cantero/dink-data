"""`dink events hits`: every frame's hit probability, from a spotter that never saw the camera. All
made up."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from dinkdata.cli import app
from dinkdata.contracts.tables import column
from dinkdata.events.candidate import Candidate
from dinkdata.events.left_out import RECORD_FILE, summary, write_left_out_hits
from dinkdata.events.train import SpotterConfig, SpotterTrainError, fit, read_games
from tests.events.rallies import SERVE_RETURN_THIRD_NET, play
from tests.events.silver import RUN_ID, SilverBucket, four_player_game, record, video_id

CAMERAS = ("c_5eed00000000000a", "c_5eed00000000000b", "c_5eed00000000000a")
"""The first and the last game share a camera."""
CONFIG = SpotterConfig(run=RUN_ID, rounds=20)


def quiet(line: str) -> None:
    """Drop a log line."""


def bucket_of(folder: Path) -> SilverBucket:
    bucket = SilverBucket(folder)
    for n, camera in enumerate(CAMERAS):
        game = four_player_game(n)
        bucket.game(video_id(n), game, camera_id=camera)
        bucket.silver(game.silver_for(video_id(n)))
    return bucket


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
    return bucket_of(tmp_path_factory.mktemp("bucket")).folder


@pytest.fixture(scope="module")
def out(folder, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("made") / "hits"
    write_left_out_hits(folder, out, CONFIG, log=quiet)
    return out


def test_every_frame_of_each_recording_has_one_row(folder, out):
    for n in range(len(CAMERAS)):
        ball = pq.read_table(folder / "runs" / RUN_ID / video_id(n) / "ball.parquet")
        hits = pq.read_table(out / f"{video_id(n)}.parquet")
        assert hits.column_names == ["frame", "t", "p_hit"]
        for name in ("frame", "t"):
            np.testing.assert_array_equal(column(hits, name), column(ball, name))
        p = column(hits, "p_hit")
        assert p.min() >= 0
        assert 0.5 < p.max() <= 1


def test_no_game_of_the_same_camera_teaches_the_spotter(folder, out):
    games = read_games(folder, RUN_ID, players=True, log=quiet)
    for n, others in enumerate(([1], [0, 2], [1])):
        spotter = fit([games[k] for k in others], CONFIG)
        expected = spotter.hit_probabilities_from(games[n].ball, games[n].inputs)
        assert pq.read_table(out / f"{video_id(n)}.parquet").equals(expected)


def test_the_record_says_what_made_the_hits(out):
    made = json.loads((out / RECORD_FILE).read_text())

    assert made["config"] == CONFIG.model_dump()
    assert made["commit"]
    assert made["scikit_learn"]
    games = made["games"]
    assert [g["video_id"] for g in games] == [video_id(n) for n in range(3)]
    assert [g["labels"] for g in games] == [
        f"labels/silver-events/{video_id(n)}/robby/v1.json" for n in range(3)
    ]
    assert [g["camera_left_out"] for g in games] == list(CAMERAS)
    assert [g["trained_on"] for g in games] == [
        [video_id(1)],
        [video_id(0), video_id(2)],
        [video_id(1)],
    ]


def test_the_summary_counts_likely_hits_inside_and_outside_the_reviewed_rallies(tmp_path):
    bucket = SilverBucket(tmp_path)
    game = four_player_game(0)
    bucket.game(video_id(0), game)
    bucket.silver(game.silver_for(video_id(0)))
    [read] = read_games(tmp_path, RUN_ID, players=True, log=quiet)
    times = column(read.ball, "t")
    minutes = float(times[-1] - times[0]) / 60
    rally = read.rallies[0][0]
    inside = sum(r.end_t - r.start_t for r, _ in read.rallies) / 60
    hits = pa.table({"p_hit": np.linspace(0.0, 0.9, len(times))})

    def at(t: float, p_hit: float) -> Candidate:
        return Candidate(0, t, p_hit, 0.0, 0.0, None, None)

    before = float(times[0])
    assert before < rally.start_t
    found = [at(rally.start_t, 0.5), at(rally.end_t, 0.9), at(rally.end_t, 0.4), at(before, 0.6)]

    assert summary(read, hits, found) == (
        f"{len(times)} rows for {len(times)} frames, p_hit 0.000 to 0.900, "
        f"{2 / inside:.1f} likely hits a minute (2 in {inside:.1f} min) inside reviewed rallies, "
        f"{1 / (minutes - inside):.1f} likely hits a minute (1 in {minutes - inside:.1f} min) "
        "outside"
    )


def test_finished_hits_are_never_replaced(folder, out):
    before = (out / RECORD_FILE).read_bytes()
    with pytest.raises(SpotterTrainError, match="never replaced"):
        write_left_out_hits(folder, out, CONFIG.model_copy(update={"seed": 1}), log=quiet)
    assert (out / RECORD_FILE).read_bytes() == before


@pytest.mark.parametrize("split", ["dev", "test"])
def test_a_game_that_isnt_train_is_refused_before_its_labels_are_read(tmp_path, split):
    bucket = bucket_of(tmp_path / "bucket")
    game = four_player_game(3)
    bucket.game(video_id(3), game, split)
    bucket.silver(game.silver_for(video_id(3))).write_text("not a game log")

    with pytest.raises(SpotterTrainError, match=f"{video_id(3)} is in the {split} split"):
        write_left_out_hits(bucket.folder, tmp_path / "hits", CONFIG, log=quiet)
    assert not (tmp_path / "hits").exists()


def test_one_camera_cant_be_left_out(tmp_path):
    bucket = SilverBucket(tmp_path)
    game = four_player_game(0)
    bucket.game(video_id(0), game)
    bucket.silver(game.silver_for(video_id(0)))

    with pytest.raises(SpotterTrainError, match="at least 2 cameras"):
        write_left_out_hits(tmp_path, tmp_path / "hits", CONFIG, log=quiet)


def test_dink_events_hits_writes_the_files_and_explains_a_refusal(tmp_path):
    bucket = SilverBucket(tmp_path / "bucket")
    for n in range(2):
        game = record([play(SERVE_RETURN_THIRD_NET, seconds=4.0)])
        bucket.game(video_id(n), game, camera_id=CAMERAS[n])
        bucket.silver(game.silver_for(video_id(n)))
    args = ["events", "hits", "--run", RUN_ID, "--folder", str(bucket.folder)]
    args += ["--out", str(tmp_path / "hits")]

    done = CliRunner().invoke(app, args)
    assert done.exit_code == 0, done.output
    assert {p.name for p in (tmp_path / "hits").iterdir()} == {
        RECORD_FILE,
        f"{video_id(0)}.parquet",
        f"{video_id(1)}.parquet",
    }
    again = CliRunner().invoke(app, args)
    assert again.exit_code == 1
    assert "never replaced" in again.output
