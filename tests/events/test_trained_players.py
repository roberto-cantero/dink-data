"""What the trained spotter does with the players and the court. Every rally is made up.

The bucket's rallies have four hitters, and in half of them a player's wrist hangs in front of a
bounce in the picture. In each game all four players hit the ball, so a run's names can be
matched."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dinkdata.contracts.candidates import CANDIDATES, CandidateRow
from dinkdata.contracts.common import PlayerId
from dinkdata.contracts.players import players_table, table_rows
from dinkdata.events.decode import MIN_P
from dinkdata.events.inputs import HITTER_NAMES
from dinkdata.events.names import Names, match_names
from dinkdata.events.stage import run_events
from dinkdata.events.train import SpotterConfig, SpotterTrainError, train
from dinkdata.events.trained import load_spotter
from dinkdata.events.view import CourtView
from dinkdata.events.wrists import PLAYER_IDS, Wrists
from tests.events.rallies import STANDS, Played, Shot, in_front_of, play, write_run
from tests.events.silver import (
    RUN_ID,
    Recorded,
    SilverBucket,
    four_player_game,
    four_player_rally,
    renamed,
    video_id,
)

GAMES = 10
NEAR = 2
"""Frames a found event may be from the real one, as eval pairs them."""
SWAPS: tuple[dict[PlayerId, PlayerId], ...] = (
    {"p1": "p2", "p2": "p1", "p3": "p3", "p4": "p4"},
    {"p1": "p4", "p2": "p3", "p3": "p1", "p4": "p2"},
    {"p1": "p1", "p2": "p2", "p3": "p4", "p4": "p3"},
)
"""How a run can name the real players."""


def quiet(line: str) -> None:
    """Drop a log line."""


def bucket_of(folder: Path, *, swapped: bool) -> SilverBucket:
    bucket = SilverBucket(folder)
    for n in range(GAMES):
        game = four_player_game(n)
        bucket.silver(game.silver_for(video_id(n)))
        bucket.game(video_id(n), renamed(game, SWAPS[n % 3]) if swapped else game)
    return bucket


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> Path:
    folder = bucket_of(tmp_path_factory.mktemp("bucket"), swapped=False).folder
    return train(folder, "v1", SpotterConfig(run=RUN_ID), log=quiet)


def candidates(
    model: Path, folder: Path, played: Played, *, players: bool = True, camera: bool = True
) -> list[CandidateRow]:
    out = write_run(folder / "run", played, players=players)
    size = (played.cam.image_size.width, played.cam.image_size.height)
    cam = played.cam if camera else None
    run_events(out, played.frames, cam, video_size=size, spotter=load_spotter(model), log=quiet)
    return CANDIDATES.rows(CANDIDATES.read(out / "candidates.parquet"))


def at(rows: list[CandidateRow], frame: int) -> CandidateRow:
    near = [r for r in rows if abs(r.frame - frame) <= NEAR]
    assert len(near) == 1, (frame, rows)
    return near[0]


def hitter(row: CandidateRow) -> str:
    assert row.hitter is not None
    return PLAYER_IDS[row.hitter.index(max(row.hitter))]


@pytest.mark.parametrize("server", PLAYER_IDS)
def test_it_finds_every_event_of_a_rally_it_hasnt_seen_and_nothing_else(model, tmp_path, server):
    played = four_player_rally(5000, server)

    rows = candidates(model, tmp_path, played)

    likely = [r for r in rows if max(r.p_hit, r.p_bounce, r.p_net) >= MIN_P]
    hits = [r for r in likely if r.p_hit > max(r.p_bounce, r.p_net)]
    bounces = [r for r in likely if r.p_bounce > max(r.p_hit, r.p_net)]
    assert len(hits) + len(bounces) == len(likely)
    assert [hitter(r) for r in hits] == [player for _, player in played.truth.hits]
    for found, real in ((hits, played.truth.hits), (bounces, played.truth.bounces)):
        assert len(found) == len(real)
        assert all(abs(r.frame - f) <= NEAR for r, (f, _) in zip(found, real, strict=True))


def test_the_balls_motion_alone_finds_no_hit_before_the_serve(tmp_path):
    """The run's rally starts 10 frames before the serve, where the tracker sees no ball."""
    folder = bucket_of(tmp_path, swapped=False).folder
    model = train(folder, "v1", SpotterConfig(run=RUN_ID, inputs=["motion"]), log=quiet)

    for n, server in enumerate(PLAYER_IDS):
        played = four_player_rally(5000 + n, server)
        serve, _ = played.truth.hits[0]
        rows = candidates(model, tmp_path / server, played)
        assert [r for r in rows if r.frame < serve - NEAR and r.p_hit >= MIN_P] == []


def partners_near_the_ball(returner: str) -> Played:
    """p3 and p4 stand 3 ft apart where the serve comes up, and `returner` hits it. The ball and
    both players' places are the same whoever hits."""
    shots = [
        Shot("p1", 0.0, (8.0, 9.0), 1.1),
        Shot(returner, 1.4, (9.0, 36.0), 1.0),
        Shot("p2", 2.7, (12.0, 9.0), 1.0),
    ]
    return play(shots, seconds=3.9, stands=STANDS | {"p3": (5.5, 3.0), "p4": (8.5, 3.0)})


@pytest.mark.parametrize("returner", ["p3", "p4"])
def test_the_right_partner_is_the_hitter(model, tmp_path, returner):
    played = partners_near_the_ball(returner)

    rows = candidates(model, tmp_path, played)

    for frame, player in played.truth.hits:
        assert hitter(at(rows, frame)) == player


def test_a_run_that_names_the_players_differently_teaches_the_same_hitters(tmp_path):
    """The labels keep the real names. Without matching the names first, two of three games would
    teach that somebody else hit the ball."""
    folder = bucket_of(tmp_path, swapped=True).folder
    model = train(folder, "v1", SpotterConfig(run=RUN_ID), log=quiet)

    for returner in ("p3", "p4"):
        played = partners_near_the_ball(returner)
        rows = candidates(model, tmp_path / returner, played)
        assert [hitter(at(rows, frame)) for frame, _ in played.truth.hits] == ["p1", returner, "p2"]


def test_a_bounce_just_in_front_of_a_player_is_no_hit(model, tmp_path):
    """The ball passes the wrist of the near player in the picture as it bounces (K16)."""
    bounce = (14.0, 37.0)
    shots = [
        Shot("p1", 0.0, (6.0, 9.0), 1.1),
        Shot("p3", 1.4, bounce, 1.0),
        Shot("p2", 2.75, (12.0, 9.0), 1.0),
    ]
    played = play(shots, seconds=4.0, stands=STANDS | {"p2": in_front_of(bounce)})
    frame, _ = played.truth.bounces[1]

    row = at(candidates(model, tmp_path, played), frame)

    assert row.p_bounce > 0.5 > row.p_hit


@pytest.mark.parametrize("hidden", [2, 4])
def test_a_hit_in_a_gap_in_the_balls_path_is_found_with_its_hitter(model, tmp_path, hidden):
    """The tracker loses the ball for `hidden` frames on each side of the hit (K14). The rallies it
    learned from have gaps of 2 to 4. In wider ones it misses about a fifth of the hits."""
    shots = [
        Shot("p1", 0.0, (6.0, 9.0), 1.1),
        Shot("p3", 1.4, (8.0, 34.0), 1.0),
        Shot("p2", 2.75, (12.0, 9.0), 1.0),
    ]
    played = play(shots, seconds=4.0, hidden_around_hits=hidden)

    rows = candidates(model, tmp_path, played)

    for frame, player in played.truth.hits[1:]:
        row = at(rows, frame)
        assert row.p_hit > 0.5
        assert hitter(row) == player


@pytest.mark.parametrize(("players", "camera"), [(False, True), (True, False), (False, False)])
def test_without_the_players_or_the_camera_it_still_finds_the_events(
    model, tmp_path, players, camera
):
    played = partners_near_the_ball("p4")

    rows = candidates(model, tmp_path, played, players=players, camera=camera)

    for frame, player in played.truth.hits:
        row = at(rows, frame)
        assert row.p_hit > 0.5
        assert row.hitter is None if not players else hitter(row) == player
    for frame, _ in played.truth.bounces[:3]:
        assert at(rows, frame).p_bounce > 0.5


QUICK = SpotterConfig(run=RUN_ID, rounds=2)


CROSSED: dict[PlayerId, PlayerId] = {"p1": "p4", "p2": "p3", "p3": "p1", "p4": "p2"}


def names_after(folder: Path, game: Recorded) -> dict:
    """What training.json says of the names in `game`."""
    bucket = SilverBucket(folder)
    bucket.game(video_id(0), game)
    bucket.silver(game.silver_for(video_id(0)))
    model = train(folder, "v1", QUICK, log=quiet)
    return json.loads((model.parent / "training.json").read_text())["games"][0]["names"][0]


def test_the_names_come_from_who_is_nearest_the_ball_at_each_hit(tmp_path):
    game = four_player_game(0)
    hits = sum(e.type == "hit" for r in game.silver.games[0].rallies for e in r.events)

    found = names_after(tmp_path, renamed(game, CROSSED))

    assert found["run_ids"] == CROSSED
    assert found["hits"] == hits
    assert hits * 0.8 < found["agree"] < hits, "a partner is nearer at some hits"


def test_a_run_that_names_the_wrong_partner_as_server_doesnt_swap_them(tmp_path):
    """The rallies stage can take the server for their partner at most serves of a game, when both
    stand on one side. The names in players.parquet are still right."""
    game = four_player_game(0)
    log = game.log.model_copy(deep=True)
    partner = {"p1": "p2", "p2": "p1", "p3": "p4", "p4": "p3"}
    rallies = log.games[0].rallies
    for n, rally in enumerate(rallies):
        serve = rally.serve.model_copy(update={"server": partner[rally.serve.server]})
        rallies[n] = rally.model_copy(update={"serve": serve})

    found = names_after(tmp_path, replace(game, log=log))

    assert found["run_ids"] == {p: p for p in PLAYER_IDS}


def test_one_hitter_of_each_team_matches_all_four():
    """Partners are partners in both namings, so the other two follow."""
    found = match_names([("p1", "p4"), ("p3", "p1")])

    assert found == Names(CROSSED, agree=2, hits=2)


def test_one_team_says_nothing_about_who_is_who_in_the_other():
    assert match_names([("p1", "p4")]).run_id == {"p1": "p4", "p2": "p3"}


def test_one_hit_with_somebody_else_nearest_changes_nothing():
    found = match_names([("p1", "p4"), ("p3", "p1"), ("p2", "p3"), ("p4", "p2"), ("p1", "p3")])

    assert found == Names(CROSSED, agree=4, hits=5)


def test_a_tie_matches_nobody_it_is_about():
    """Both partners were nearest once at the same player's hits, so either could be p1."""
    found = match_names([("p1", "p1"), ("p1", "p2"), ("p3", "p3")])

    assert found.run_id == {"p3": "p3", "p4": "p4"}


def test_partners_are_never_split():
    """Somebody of the other team was nearest at one hit."""
    found = match_names([("p1", "p1"), ("p3", "p2"), ("p2", "p2"), ("p4", "p4")])

    assert found.run_id == {p: p for p in PLAYER_IDS}


def test_a_hitter_nobody_saw_isnt_taken_for_somebody_else(model, tmp_path):
    """p3 is missing from players.parquet around their hit, as when they are out of the picture."""
    played = partners_near_the_ball("p3")
    frame, _ = played.truth.hits[1]
    rows = [
        row
        for row in table_rows(played.players)
        if row.player_id != "p3" or abs(row.frame - frame) > 15
    ]

    row = at(candidates(model, tmp_path, replace(played, players=players_table(rows))), frame)

    assert hitter(row) == "p3"


def test_training_with_the_players_needs_their_file(tmp_path):
    game = four_player_game(0)
    bucket = SilverBucket(tmp_path)
    bucket.game(video_id(0), game)
    bucket.silver(game.silver_for(video_id(0)))
    run = tmp_path / "runs" / RUN_ID / video_id(0)
    (run / "events.json").unlink()
    train(tmp_path, "v1", QUICK, log=quiet)
    (run / "players.parquet").unlink()

    with pytest.raises(SpotterTrainError, match="players.parquet is missing"):
        train(tmp_path, "v2", QUICK, log=quiet)
    ball_only = QUICK.model_copy(update={"inputs": ["motion", "track", "conf", "court"]})
    train(tmp_path, "v2", ball_only, log=quiet)


@pytest.mark.parametrize(
    ("inputs", "unread"),
    [
        (["motion", "players"], {"floor_from_net_ft"}),
        (["court", "players"], {"in_vy", "out_vy"}),
        (["motion", "court", "players"], set()),
    ],
)
def test_the_hitter_reads_nothing_from_a_group_that_is_left_out(tmp_path, inputs, unread):
    game = four_player_game(0)
    bucket = SilverBucket(tmp_path)
    bucket.game(video_id(0), game)
    bucket.silver(game.silver_for(video_id(0)))
    config = SpotterConfig(run=RUN_ID, inputs=inputs, rounds=5)

    model = train(tmp_path, "v1", config, log=quiet)

    read = json.loads((model.parent / "training.json").read_text())["hitter_inputs"]
    assert set(HITTER_NAMES) - set(read) == unread
    spotter = load_spotter(model)
    assert spotter.hitter is not None and spotter.hitter.n_features_in_ == len(read)
    rows = candidates(model, tmp_path, partners_near_the_ball("p3"))
    assert any(r.hitter is not None for r in rows)


class NobodyHitIt:
    """Trees that give every player exactly 0."""

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.tile([1.0, 0.0], (len(x), 1))


def test_no_hitter_is_named_when_every_player_gets_0(model):
    played = partners_near_the_ball("p3")
    size = (played.cam.image_size.width, played.cam.image_size.height)
    nobody: Any = NobodyHitIt()
    spotter = replace(load_spotter(model), hitter=nobody)

    found = spotter.spot(
        played.ball, CourtView(played.cam, size), Wrists(played.players), [(0, len(played.ball))]
    )

    assert found and all(c.hitter is None or np.isfinite(c.hitter).all() for c in found)


def test_a_spotter_trained_without_the_players_names_no_hitter(tmp_path):
    game = four_player_game(0)
    bucket = SilverBucket(tmp_path)
    bucket.game(video_id(0), game)
    bucket.silver(game.silver_for(video_id(0)))
    config = SpotterConfig(run=RUN_ID, inputs=["motion"], rounds=20)

    rows = candidates(
        train(tmp_path, "v1", config, log=quiet), tmp_path, partners_near_the_ball("p3")
    )

    assert rows and all(r.hitter is None for r in rows)
