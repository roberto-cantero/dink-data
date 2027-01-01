"""From moments of play to the serves that start rallies (#340)."""

from dataclasses import replace

import numpy as np
import pytest

from dinkdata.players.ball_serves import PeopleByFrame
from dinkdata.players.flights import Flight
from dinkdata.players.game_mode import MODE_CONF, Run, mode_segments
from dinkdata.players.play_inputs import HitsSeen
from dinkdata.players.play_rallies import EARLY_S, FITS_S, MIN_STRETCH_S, play_serves, stretches
from dinkdata.players.rallies import build_games
from tests.players.test_ball_serves import (
    FAR_FRONT,
    FAR_RECEIVER,
    NEAR_FLIGHT,
    NEAR_PARTNER,
    NEAR_SERVES,
    players,
    track,
)
from tests.players.test_flights import CLOCK, NEAR_SERVER
from tests.players.test_rallies import call

T = np.arange(0, 100, 0.1)
AROUND = [call(20.0, "p1"), call(80.0, "p3")]
ENDS = [(20.0, 25.0), (80.0, 85.0)]
"""The stretches of the first and the last serve in `AROUND`."""


def likely(*spans, p=0.9) -> np.ndarray:
    """A probability of `p` in the spans and 0.1 elsewhere."""
    out = np.full(len(T), 0.1)
    for start, end in spans:
        out[(start - 0.01 <= T) & (end + 0.01 >= T)] = p
    return out


def spans(p, at_least=0.5, join_s=1.0):
    return [pytest.approx(s) for s in stretches(T, p, at_least=at_least, join_s=join_s)]


def test_likely_moments_in_a_row_are_one_stretch():
    assert spans(likely((10, 14), (30, 31))) == [(10, 14), (30, 31)]


def test_a_moment_counts_from_the_limit_on():
    assert spans(likely((10, 14), p=0.6), at_least=0.6) == [(10, 14)]
    assert spans(likely((10, 14), p=0.6), at_least=0.7) == []


def test_two_stretches_close_together_are_one():
    p = likely((10, 14), (15.5, 18))
    assert spans(p, join_s=1.0) == [(10, 14), (15.5, 18)]
    assert spans(p, join_s=2.0) == [(10, 18)]


def test_a_flicker_is_no_stretch_unless_it_joins_one():
    flicker = MIN_STRETCH_S - 0.2
    assert spans(likely((10, 10 + flicker))) == []
    assert spans(likely((10, 10 + flicker), (11, 14))) == [(10, 14)]


def serves(calls, found, flights=(), table=None, hits=None):
    table = table if table is not None else players(50, NEAR_SERVES)
    return play_serves(calls, found, list(flights), track(), PeopleByFrame(table), hits)


def one_game(calls):
    """The game of these serves, with every frame looked up on the ball's own clock."""
    on_clock = [replace(c, frame=int(np.searchsorted(CLOCK, c.t - 1e-6))) for c in calls]
    (game,) = build_games(on_clock, CLOCK, None, last_t=100.0)
    return game


def test_a_line_up_at_the_start_of_play_is_the_serve_as_today():
    calls = [AROUND[0], call(50.0, "p3"), AROUND[1]]
    found = [ENDS[0], (50.0 + FITS_S - 0.1, 58.0), ENDS[1]]
    assert serves(calls, found, [NEAR_FLIGHT]) == calls


def test_a_line_up_with_play_after_it_counts_even_when_the_ball_was_lost():
    calls = [AROUND[0], call(50.0, "p3", no_ball=True), AROUND[1]]
    assert not serves(calls, [ENDS[0], (50.0, 58.0), ENDS[1]])[1].no_ball


def test_a_line_up_without_play_gives_no_rally_but_ends_the_one_before():
    calls = [AROUND[0], call(50.0, "p3"), AROUND[1]]
    got = serves(calls, ENDS)
    assert [c.no_ball for c in got] == [False, True, False]
    game = one_game(got)
    assert [r.start_t for r in game.rallies] == [20.0, 80.0]
    assert game.rallies[0].end_t == pytest.approx(calls[1].formation_start_t, abs=0.04)


def test_the_first_and_the_last_serve_stay_as_today_without_any_play():
    assert serves(AROUND, []) == AROUND


def test_play_without_a_line_up_starts_at_its_first_trip():
    (_, added, _) = serves(AROUND, [ENDS[0], (50.4, 55.0), ENDS[1]], [NEAR_FLIGHT])
    assert added.t == pytest.approx(50.0, abs=0.04)
    assert CLOCK[added.frame] == added.t
    assert (added.half, added.side) == ("near", "right")
    assert added.server in ("p1", "p2")
    assert not added.server_known
    assert added.team_known and added.team_conf >= 0.5


def test_a_trip_long_before_the_play_does_not_start_it():
    early = replace(NEAR_FLIGHT, start_t=50.0 - EARLY_S - 0.2, cross_t=49.0)
    (_, added, _) = serves(AROUND, [ENDS[0], (50.0, 55.0), ENDS[1]], [early])
    assert added.t == pytest.approx(50.0, abs=0.04)
    assert not added.team_known


def hits(*at) -> HitsSeen:
    t, half = zip(*at, strict=True)
    return HitsSeen(CLOCK, np.zeros(len(CLOCK)), np.array(t), tuple(half))


def test_the_first_hit_starts_the_rally_when_it_comes_before_the_trip():
    found = [ENDS[0], (50.0, 55.0), ENDS[1]]
    (_, added, _) = serves(AROUND, found, [NEAR_FLIGHT], hits=hits((49.7, None), (51.0, "far")))
    assert added.t == pytest.approx(49.7, abs=0.04)
    assert added.half == "near"


def test_without_a_trip_the_team_comes_from_the_half_of_the_first_hit():
    found = [ENDS[0], (50.0, 55.0), ENDS[1]]
    (_, added, _) = serves(AROUND, found, hits=hits((50.0, "near"), (51.0, "far")))
    assert added.half == "near"
    assert added.team_known


def test_a_first_trip_that_is_no_serve_leaves_the_team_unknown():
    """Both near players stand at the kitchen, so the ball they send over is no serve."""
    table = players(50, NEAR_SERVES | {"p1": (15.0, 30.0), "p2": (5.0, 30.0)})
    found = [ENDS[0], (50.0, 55.0), ENDS[1]]
    (_, added, _) = serves(AROUND, found, [NEAR_FLIGHT], table)
    assert not added.team_known
    assert added.conf == 0


@pytest.mark.parametrize(
    "ids", [{}, {"p1": NEAR_SERVER, "p2": NEAR_PARTNER, "p3": FAR_RECEIVER, "p4": FAR_FRONT}]
)
def test_play_with_no_trip_and_no_hit_still_gives_a_rally_of_an_unknown_team(ids):
    table = players(50, ids or [(None, NEAR_SERVER), (None, FAR_RECEIVER)])
    (_, added, _) = serves(AROUND, [ENDS[0], (50.0, 55.0), ENDS[1]], table=table)
    assert added.t == pytest.approx(50.0, abs=0.04)
    assert not added.team_known and not added.server_known
    assert added.conf == 0


def test_a_line_up_in_the_middle_of_play_neither_serves_nor_ends_the_rally():
    calls = [AROUND[0], call(50.0, "p3"), call(58.0, "p1"), AROUND[1]]
    got = serves(calls, [ENDS[0], (50.0, 65.0), ENDS[1]])
    assert got == [calls[0], calls[1], calls[3]]


@pytest.mark.parametrize("span", [(5.0, 9.0), (90.0, 95.0), (15.0, 24.0)])
def test_play_that_does_not_start_between_the_first_and_the_last_serve_adds_nothing(span):
    trip = replace(NEAR_FLIGHT, start_t=span[0] + 6, cross_t=span[0] + 6.5)
    assert serves(AROUND, [span], [trip]) == AROUND


def test_one_stretch_takes_one_line_up_the_nearest():
    calls = [AROUND[0], call(47.5, "p3"), call(50.5, "p1"), AROUND[1]]
    got = serves(calls, [ENDS[0], (50.0, 55.0), ENDS[1]])
    assert [(c.t, c.no_ball) for c in got] == [
        (20, False),
        (47.5, True),
        (50.5, False),
        (80, False),
    ]


def test_a_rally_ends_after_it_starts_when_the_next_line_up_began_before_it():
    calls = [AROUND[0], call(60.0, "p3", formation_start_t=49.0), AROUND[1]]
    flight = Flight(start_t=50.0, cross_t=50.5, half="near", x=15.0)
    got = serves(calls, [ENDS[0], (50.0, 55.0), (60.0, 65.0), ENDS[1]], [flight])
    game = one_game(got)
    assert [r.start_t for r in game.rallies] == pytest.approx([20, 50, 60, 80], abs=0.04)
    assert game.rallies[1].end_t == pytest.approx(55.0, abs=0.11)


def test_a_run_with_no_ball_after_any_serve_stays_as_it_is():
    calls = [replace(c, no_ball=True) for c in AROUND]
    assert serves(calls, [(50.0, 55.0)], [NEAR_FLIGHT]) == calls


def test_a_rally_of_an_unknown_team_does_not_make_its_game_less_sure():
    calls = serves(AROUND, [ENDS[0], (50.0, 55.0), ENDS[1]])
    segments = mode_segments([Run("game", calls)], [one_game(calls)], CLOCK)
    assert [s.conf for s in segments if s.type == "game"] == [0.8]


def test_a_game_in_which_no_serving_team_is_known_is_as_sure_as_the_simple_rules():
    calls = [call(t, "p1", conf=0.0, team_conf=0.0) for t in (20.0, 50.0)]
    segments = mode_segments([Run("game", calls)], [one_game(calls)], CLOCK)
    assert [s.conf for s in segments if s.type == "game"] == [MODE_CONF]


def test_two_rallies_never_start_at_the_same_serve():
    """The trip is inside the first stretch, and also the serve of the second one's line-up."""
    calls = [AROUND[0], call(54.0, "p1"), AROUND[1]]
    calls[1] = replace(calls[1], frame=int(np.searchsorted(CLOCK, 54.0 - 1e-6)))
    trip = replace(NEAR_FLIGHT, start_t=54.0, cross_t=54.5)
    got = serves(calls, [ENDS[0], (50.0, 54.5), (56.0, 60.0), ENDS[1]], [trip])
    assert [c.t for c in got] == [20.0, 54.0, 80.0]
