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
from dinkdata.contracts.common import PlayerId, load
from dinkdata.contracts.events import Bounce, Hit
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.players import players_table, table_rows
from dinkdata.contracts.tables import column
from dinkdata.events.candidate import MIN_P
from dinkdata.events.inputs import GROUPS, HITTER_NAMES
from dinkdata.events.names import LabelledHit, Names, match_names
from dinkdata.events.stage import run_events
from dinkdata.events.train import SpotterConfig, SpotterTrainError, read_games, train
from dinkdata.events.trained import load_spotter
from dinkdata.events.view import CourtView
from dinkdata.events.wrists import PLAYER_IDS, Pair, Wrists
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


@pytest.fixture(scope="module")
def all_inputs_model(tmp_path_factory) -> Path:
    folder = bucket_of(tmp_path_factory.mktemp("bucket"), swapped=False).folder
    config = SpotterConfig(run=RUN_ID, inputs=list(GROUPS))
    return train(folder, "v1", config, log=quiet)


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
    all_inputs_model, tmp_path, players, camera
):
    """The chosen inputs leave out `track`. Without the players they then miss the serve of these
    noise-free rallies, but not of real ones: see the PR of #283."""
    played = partners_near_the_ball("p4")

    rows = candidates(all_inputs_model, tmp_path, played, players=players, camera=camera)

    for frame, player in played.truth.hits:
        row = at(rows, frame)
        assert row.p_hit > 0.5
        assert row.hitter is None if not players else hitter(row) == player
    for frame, _ in played.truth.bounces[:3]:
        assert at(rows, frame).p_bounce > 0.5


@pytest.mark.parametrize(("players", "camera"), [(False, True), (True, False), (False, False)])
def test_the_chosen_inputs_miss_at_most_the_serve_without_the_players_or_the_camera(
    model, tmp_path, players, camera
):
    """The default of `dink run`. It needs the players to find the serve here, but nothing else."""
    played = partners_near_the_ball("p4")

    rows = candidates(model, tmp_path, played, players=players, camera=camera)

    for frame, player in played.truth.hits if players else played.truth.hits[1:]:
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

    assert found == {"matched": hits, "agree": found["agree"], "hits": hits, "swaps": []}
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

    found = hitters_after(tmp_path, replace(game, log=log))

    assert found == real_hitters(game)


def real_hitters(game: Recorded) -> dict[int, PlayerId]:
    """The labelled hitter at each hit's frame."""
    events = [e for r in game.silver.games[0].rallies for e in r.events]
    return {e.frame: e.player for e in events if isinstance(e, Hit) and e.player is not None}


def hitters_after(folder: Path, game: Recorded) -> dict[int, PlayerId]:
    """The run's player that training learns as the hitter, at each hit's frame."""
    bucket = SilverBucket(folder)
    bucket.game(video_id(0), game)
    bucket.silver(game.silver_for(video_id(0)))
    (read,) = read_games(folder, RUN_ID, players=True, log=quiet)
    return {
        frame: PLAYER_IDS[read.hitters[frame]]
        for frame in real_hitters(game)
        if read.hitters[frame] >= 0
    }


def swapped(game: Recorded, a: PlayerId, b: PlayerId, *stretches: tuple[int, int]) -> Recorded:
    """The same recording from a tracker that trades the ids of `a` and `b` in each stretch, from
    its first frame up to and not including its last."""
    other = {a: b, b: a}
    rows = [
        row.model_copy(update={"player_id": other[row.player_id]})
        if row.player_id in other and any(first <= row.frame < last for first, last in stretches)
        else row
        for row in table_rows(game.players)
    ]
    return replace(game, players=players_table(rows))


def test_a_swap_that_lasts_to_the_end_changes_the_hitters_after_it(tmp_path):
    """The tracker trades p1 and p2 in the middle of the second rally and never trades back."""
    game = four_player_game(0)
    real = real_hitters(game)
    at_frame = sorted(real)[len(real) // 3] + 10
    trade: dict[PlayerId, PlayerId] = {"p1": "p2", "p2": "p1", "p3": "p3", "p4": "p4"}

    found = hitters_after(tmp_path, swapped(game, "p1", "p2", (at_frame, 10**6)))

    assert found == {f: trade[p] if f >= at_frame else p for f, p in real.items()}


def test_swaps_that_last_for_one_hit_change_only_that_hitter(tmp_path):
    """The ids trade and trade back inside a rally, a few samples on each side of a hit."""
    game = four_player_game(0)
    real = real_hitters(game)
    far = [frame for frame, player in sorted(real.items()) if player in ("p3", "p4")]
    wrong = [far[1], far[4]]

    found = hitters_after(tmp_path, swapped(game, "p3", "p4", *((f - 12, f + 13) for f in wrong)))

    other: dict[PlayerId, PlayerId] = {"p3": "p4", "p4": "p3"}
    assert found == {f: other[p] if f in wrong else p for f, p in real.items()}


def hit(n: int, player: PlayerId, near: PlayerId, *, t: float | None = None) -> LabelledHit:
    """Hit `n`, a second after the one before, with `near` 1 ft from the ball and the rest 9 ft."""
    away = np.where(np.array(PLAYER_IDS) == near, 1.0, 9.0)
    return LabelledHit(f"e{n}", float(n) if t is None else t, player, away)


def matched(hits: list[tuple[PlayerId, PlayerId]]) -> tuple[list[PlayerId | None], Names]:
    """The run's id of each hitter, when nothing is known of where the players stand."""
    found = match_names([hit(n, *pair) for n, pair in enumerate(hits)], {})
    return [found.run_id.get(f"e{n}") for n in range(len(hits))], found


def test_one_hitter_of_each_team_matches_their_partners_too():
    """Partners are partners in both namings. Each partner's hit has all four equally near."""
    even = np.full(4, 3.0)
    hits = [hit(0, "p1", "p4"), hit(1, "p3", "p1")]
    hits += [LabelledHit("p2", 2.0, "p2", even), LabelledHit("p4", 3.0, "p4", even)]

    found = match_names(hits, {})

    assert found.run_id == {"e0": "p4", "e1": "p1", "p2": "p3", "p4": "p2"}


def test_one_team_says_nothing_about_who_is_who_in_the_other():
    even = np.full(4, 3.0)

    found = match_names([hit(0, "p1", "p4"), LabelledHit("e1", 1.0, "p3", even)], {})

    assert found.run_id == {"e0": "p4"}


def test_one_hit_with_somebody_else_nearest_changes_no_other_hit():
    """That hit is left out, because the player it should be is 9 ft from the ball."""
    players, found = matched(
        [("p1", "p4"), ("p3", "p1"), ("p2", "p3"), ("p4", "p2"), ("p1", "p3"), ("p1", "p4")]
    )

    assert players == ["p4", "p1", "p3", "p2", None, "p4"]
    assert (found.agree, found.hits, found.swaps) == (5, 6, ())


def test_a_tie_matches_nobody_it_is_about():
    """Both partners were nearest once at the same player's hits, so either could be p1."""
    players, _ = matched([("p1", "p1"), ("p1", "p2"), ("p3", "p3")])

    assert players == [None, None, "p3"]


def test_partners_are_never_split():
    """Somebody of the other team was nearest at one hit."""
    players, _ = matched([("p1", "p1"), ("p3", "p2"), ("p2", "p2"), ("p4", "p4")])

    assert players == ["p1", None, "p2", "p4"]


def standing(apart: float, *, swap_at: float = 1e9, seconds: float = 10.0) -> Pair:
    """p1 and p2 `apart` body heights from each other, and their ids trade at `swap_at`."""
    t = np.arange(0.0, seconds, 0.1)
    xy = np.zeros((len(t), 2, 2))
    xy[:, 1, 0] = apart * 200.0
    late = t >= swap_at
    xy[late] = xy[late][:, ::-1]
    return Pair(t, xy, np.full(len(t), 200.0))


def test_partners_who_cross_are_told_apart_by_the_hits_after():
    """They stand in one place when the ids trade, so the boxes show no jump."""
    hits = [hit(n, "p1", "p1" if n < 5 else "p2") for n in range(10)]

    found = match_names(hits, {"A": standing(0.0)})

    assert [found.run_id[h.id] for h in hits] == ["p1"] * 5 + ["p2"] * 5
    assert len(found.swaps) == 1


def test_two_hits_with_the_partner_nearest_arent_a_swap_when_nobody_jumped():
    """The boxes stay 3 body heights apart, so the ids can't have traded."""
    hits = [hit(n, "p1", "p2" if n in (4, 5) else "p1") for n in range(10)]

    found = match_names(hits, {"A": standing(3.0)})

    assert set(found.run_id.values()) == {"p1"}
    assert (found.agree, found.swaps) == (8, ())


def test_a_jump_is_a_swap_even_with_one_hit_after_it():
    hits = [hit(1, "p1", "p1"), hit(2, "p1", "p1"), hit(6, "p1", "p2")]

    found = match_names(hits, {"A": standing(3.0, swap_at=4.05)})

    assert found.run_id == {"e1": "p1", "e2": "p1", "e6": "p2"}
    assert [(s.team, round(s.t, 1)) for s in found.swaps] == [("A", 4.1)]


@pytest.mark.parametrize(("odd", "swapped_to"), [(1, None), (2, "p2")])
def test_two_clear_hits_between_crossings_are_a_swap_and_one_isnt(odd, swapped_to):
    """The partners stand together all the time, so the boxes say nothing. One odd hit is left out
    and changes no other."""
    hits = [hit(n, "p1", "p2" if 4 <= n < 4 + odd else "p1") for n in range(10)]

    found = match_names(hits, {"A": standing(0.0)})

    expected = [swapped_to if 4 <= n < 4 + odd else "p1" for n in range(10)]
    assert [found.run_id.get(h.id) for h in hits] == expected


def test_a_hitter_the_tracker_lost_is_left_out():
    """At the third hit the box named p1 is on somebody 9 ft from the ball, so it isn't the
    hitter. At the fourth the run sees no p1 at all, which teaches nothing wrong."""
    hits = [hit(n, "p1", "p1") for n in range(4)]
    hits[2] = replace(hits[2], away_ft=np.array([9.0, 12.0, 20.0, 20.0]))
    hits[3] = replace(hits[3], away_ft=np.array([np.nan, 12.0, 20.0, 20.0]))

    found = match_names(hits, {"A": standing(3.0)})

    assert found.run_id == {"e0": "p1", "e1": "p1", "e3": "p1"}


def test_a_hit_at_the_moment_of_a_swap_is_left_out():
    """The wrist there is between two people."""
    hits = [hit(1, "p1", "p1"), hit(4, "p1", "p1", t=4.05), hit(6, "p1", "p2")]

    found = match_names(hits, {"A": standing(3.0, swap_at=4.05)})

    assert found.run_id == {"e1": "p1", "e6": "p2"}


def test_a_hit_far_from_any_sight_of_both_partners_isnt_matched_against_the_ball():
    """The ids trade while only one partner is seen, so the boxes can't show it. Both are seen again
    at 65 s, and the hits at 22 and 26 s are 5 ft from the player the history gives them."""
    before, after = standing(3.0, seconds=5.0), standing(3.0, swap_at=0.0, seconds=5.0)
    gap = Pair(
        np.concatenate([before.t, after.t + 65.0]),
        np.concatenate([before.xy, after.xy]),
        np.concatenate([before.height, after.height]),
    )
    first, second = np.array([1.0, 5.0, 20.0, 20.0]), np.array([5.0, 1.0, 20.0, 20.0])
    seen = [(t, first) for t in (1.0, 2.0, 3.0, 10.0, 15.0)]
    seen += [(t, second) for t in (22.0, 26.0, 66.0, 67.0, 68.0)]
    hits = [LabelledHit(f"e{t:.0f}", t, "p1", away) for t, away in seen]

    found = match_names(hits, {"A": gap})

    assert found.run_id == {
        **{f"e{t}": "p1" for t in (1, 2, 3, 10, 15)},
        **{f"e{t}": "p2" for t in (66, 67, 68)},
    }


def test_a_swap_outside_the_labelled_hits_isnt_counted():
    """A recording can hold hours of other play, and each labelled game has its own count."""
    hits = [hit(n, "p1", "p1") for n in range(1, 4)]

    found = match_names(hits, {"A": standing(3.0, swap_at=6.05)})

    assert set(found.run_id.values()) == {"p1"}
    assert found.swaps == ()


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


def test_the_floor_point_is_never_saved_as_the_balls_position(model, tmp_path):
    """The trees read where the ball would be if it were on the floor, in feet. Every saved place
    is the ball's pixel in the picture (docs/COURT.md)."""
    played = four_player_rally(5000, "p1")
    x, y = column(played.ball, "x"), column(played.ball, "y")
    seen = column(played.ball, "visible")
    size = (played.cam.image_size.width, played.cam.image_size.height)
    view, wrists = CourtView(played.cam, size), Wrists(played.players)

    found = load_spotter(model).spot(played.ball, view, wrists, [(0, len(played.ball))])

    in_view = [c for c in found if seen[c.frame]]
    assert {f for f, _ in played.truth.bounces if seen[f]} <= {
        c.frame + k for c in in_view for k in range(-NEAR, NEAR + 1)
    }
    for c in in_view:
        assert c.xy == pytest.approx((x[c.frame], y[c.frame]))

    candidates(model, tmp_path, played)
    log = load(EventLog, tmp_path / "run" / "events.json")
    bounces = [e for r in log.games[0].rallies for e in r.events if isinstance(e, Bounce)]
    saved = [b for b in bounces if seen[b.frame]]
    assert saved
    for bounce in saved:
        assert bounce.image_xy == pytest.approx((x[bounce.frame], y[bounce.frame]))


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

    assert found and all(c.hitter is None for c in found)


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
