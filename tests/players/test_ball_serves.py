"""Serves the formation misses, found from the ball (DESIGN 6.6 step 7, #263)."""

from dataclasses import replace

import numpy as np
import pyarrow as pa
import pytest

from dinkdata.court.floor import court_to_image
from dinkdata.court.zones import Point
from dinkdata.players.ball_serves import (
    MIN_APART_S,
    PAUSE_S,
    add_ball_serves,
)
from dinkdata.players.flights import Flight, find_flights
from dinkdata.players.rallies import build_games
from dinkdata.players.serve_time import BallSeen
from tests.court.cameras import HEIGHT, SETUPS, WIDTH, looking_at
from tests.players.test_rallies import call

CLOCK = np.round(np.arange(0, 300, 1 / 30), 4)
"""Every frame's t. Real recordings drop frames, so the code only ever looks times up."""

NEAR_SERVER, FAR_SERVER = (15.0, 45.0), (5.0, -1.0)
NEAR_PARTNER, FAR_PARTNER = (5.0, 45.0), (15.0, -1.0)
FAR_RECEIVER, FAR_FRONT = (5.0, -2.0), (15.0, 14.0)
NEAR_RECEIVER, NEAR_FRONT = (15.0, 46.0), (5.0, 30.0)


def flight_path(start: tuple[float, float], end: tuple[float, float], at: float, seconds=1.0):
    """(t, x, y, height) of a ball hit at waist height that lands at `end`."""
    out = []
    for t in CLOCK[(at <= CLOCK) & (at + seconds >= CLOCK)]:
        k = (t - at) / seconds
        height = 2.5 + 8 * k * (1 - k) * 2.2 - 2.5 * k
        out.append((t, *(np.array(start) + k * (np.array(end) - start)), height))
    return out


def seen(camera, *paths) -> BallSeen:
    rows = np.array(sorted(p for path in paths for p in path))
    xy = court_to_image(camera, rows[:, 1:], video_size=(WIDTH, HEIGHT))
    inside = (xy >= 0).all(axis=1) & (xy[:, 0] <= WIDTH) & (xy[:, 1] <= HEIGHT)
    t = rows[inside, 0]
    return BallSeen(
        frame=np.searchsorted(CLOCK, t - 1e-6),
        t=t,
        x=xy[inside, 0],
        y=xy[inside, 1],
        clock_frame=np.arange(len(CLOCK)),
        clock_t=CLOCK,
    )


def track(ball_t=()) -> BallSeen:
    """A ball track with only a clock, for the tests that give the flights themselves."""
    t = np.array(ball_t, dtype=float)
    return BallSeen(np.searchsorted(CLOCK, t), t, t * 0, t * 0, np.arange(len(CLOCK)), CLOCK)


def players(at: float, feet: dict[str, Point] | list[tuple[None, Point]], seconds=4.0) -> pa.Table:
    """players.parquet's columns for people who stand still around `at`, ten frames a second."""
    people = list(feet.items()) if isinstance(feet, dict) else feet
    rows = [
        (int(np.searchsorted(CLOCK, t)), float(t), name, list(foot))
        for t in CLOCK[(at - seconds / 2 <= CLOCK) & (at + seconds / 2 >= CLOCK)][::3]
        for name, foot in people
    ]
    frame, t, ids, foot = zip(*rows, strict=True)
    return pa.table({"frame": frame, "t": t, "player_id": pa.array(ids, pa.string()),
                     "foot_court": foot})  # fmt: skip


NEAR_SERVES = {"p1": NEAR_SERVER, "p2": NEAR_PARTNER, "p3": FAR_RECEIVER, "p4": FAR_FRONT}
FAR_SERVES = {"p1": NEAR_RECEIVER, "p2": NEAR_FRONT, "p3": FAR_SERVER, "p4": FAR_PARTNER}
NEAR_FLIGHT = Flight(start_t=50.0, cross_t=50.5, half="near", x=15.0)
FAR_FLIGHT = Flight(start_t=50.0, cross_t=50.5, half="far", x=5.0)
AROUND = [call(20.0, "p1"), call(80.0, "p3")]


@pytest.mark.parametrize("setup", SETUPS)
def test_a_serve_from_either_end_is_a_flight(setup):
    camera = looking_at(**SETUPS[setup])
    near = flight_path(NEAR_SERVER, (5.0, 8.0), 10.0)
    far = flight_path(FAR_SERVER, (14.0, 34.0), 30.0)
    first, second = find_flights(seen(camera, near, far), camera)
    assert (first.half, second.half) == ("near", "far")
    assert first.start_t == pytest.approx(10.0, abs=0.5)
    assert second.start_t == pytest.approx(30.0, abs=1.0)
    assert first.cross_t > first.start_t


@pytest.mark.parametrize("setup", SETUPS)
def test_a_ball_that_stays_in_one_half_is_no_flight(setup):
    camera = looking_at(**SETUPS[setup])
    toss = [(t, 15.0, 42.0, 3.0) for t in CLOCK[300:360]]
    dink = [(t, 8.0 + (t - 20), 10.0, 1.0) for t in CLOCK[600:660]]
    assert find_flights(seen(camera, toss, dink), camera) == []


def test_a_flight_the_tracker_loses_for_long_is_no_flight():
    camera = looking_at(**SETUPS["dtl_high"])
    path = flight_path(NEAR_SERVER, (5.0, 8.0), 10.0, seconds=4.0)
    path = [p for p in path if not 10.3 < p[0] < 13.0]
    assert find_flights(seen(camera, path), camera) == []


def test_a_flight_after_a_pause_adds_the_serve_the_formation_missed():
    (first, added, last) = add_ball_serves(AROUND, [NEAR_FLIGHT], track(), players(50, NEAR_SERVES))
    assert (first, last) == tuple(AROUND)
    assert added.t == pytest.approx(50.0, abs=0.04)
    assert CLOCK[added.frame] == added.t
    assert (added.half, added.side) == ("near", "right")
    assert added.timed_by == "ball"
    assert added.formation_start_t < added.t
    assert added.server in ("p1", "p2")


def test_a_far_flight_takes_the_far_team_and_the_far_players_own_side():
    (_, added, _) = add_ball_serves(AROUND, [FAR_FLIGHT], track(), players(50, FAR_SERVES))
    assert added.server in ("p3", "p4")
    assert (added.half, added.side) == ("far", "right")


def test_a_hidden_server_is_unknown_and_the_team_comes_from_where_the_ball_starts():
    """The camera cuts off both near players. The far pair still says which team is near."""
    feet = {"p3": FAR_RECEIVER, "p4": FAR_FRONT}
    (_, added, _) = add_ball_serves(AROUND, [NEAR_FLIGHT], track(), players(50, feet))
    assert added.server in ("p1", "p2")
    assert not added.server_known
    assert added.conf < 0.5


def test_a_hidden_server_is_guessed_as_the_partner_of_the_one_in_view():
    feet = {"p1": NEAR_PARTNER, "p3": FAR_RECEIVER, "p4": FAR_FRONT}
    (_, added, _) = add_ball_serves(AROUND, [NEAR_FLIGHT], track(), players(50, feet))
    assert added.server == "p2"
    assert not added.server_known


def test_the_receivers_place_gives_the_side_before_the_balls_start_does():
    """The sight line of a ball in the air is a rough guide to where it starts."""
    feet = NEAR_SERVES | {"p3": (15.0, -2.0), "p4": (5.0, 14.0)}
    (_, added, _) = add_ball_serves(AROUND, [NEAR_FLIGHT], track(), players(50, feet))
    assert added.side == "left"
    assert added.server == "p2"
    assert added.receiver == "p3"


def test_without_two_receivers_the_balls_start_gives_the_side():
    feet = {"p1": NEAR_SERVER, "p2": NEAR_PARTNER, "p3": FAR_RECEIVER}
    left = replace(NEAR_FLIGHT, x=4.0)
    (_, right, _) = add_ball_serves(AROUND, [NEAR_FLIGHT], track(), players(50, feet))
    (_, other, _) = add_ball_serves(AROUND, [left], track(), players(50, feet))
    assert (right.side, right.server) == ("right", "p1")
    assert (other.side, other.server) == ("left", "p2")


def test_a_server_seen_on_the_serving_side_is_a_guess_and_stays_unknown():
    """The players who line up late or half out of view are named right only half the time."""
    (_, added, _) = add_ball_serves(AROUND, [NEAR_FLIGHT], track(), players(50, NEAR_SERVES))
    assert added.server == "p1"
    assert not added.server_known
    assert added.team_conf >= 0.5


def test_teams_that_switched_ends_swap_the_serving_team():
    feet = {"p3": NEAR_SERVER, "p4": NEAR_PARTNER, "p1": FAR_RECEIVER, "p2": FAR_FRONT}
    around = [call(20.0, "p1", half="far"), call(80.0, "p3", half="near")]
    (_, added, _) = add_ball_serves(around, [NEAR_FLIGHT], track(), players(50, feet))
    assert added.server in ("p3", "p4")


def test_a_flight_in_the_middle_of_play_adds_nothing():
    before = Flight(start_t=50 - PAUSE_S, cross_t=50.4 - PAUSE_S, half="far", x=5.0)
    after = [before, NEAR_FLIGHT]
    table = players(50, NEAR_SERVES, seconds=4 * PAUSE_S)
    added = add_ball_serves(AROUND, after, track(), table)
    assert all(c.t != pytest.approx(50.0, abs=0.04) for c in added)


@pytest.mark.parametrize("gap", [-MIN_APART_S + 0.5, MIN_APART_S - 0.5])
def test_a_flight_next_to_a_found_serve_adds_nothing(gap):
    calls = [call(20.0, "p1"), call(50.0 + gap, "p3"), call(80.0, "p3")]
    assert add_ball_serves(calls, [NEAR_FLIGHT], track(), players(50, NEAR_SERVES)) == calls


def test_a_flight_while_the_hitting_team_is_at_the_kitchen_adds_nothing():
    feet = NEAR_SERVES | {"p1": (15.0, 30.0), "p2": (5.0, 30.0)}
    assert add_ball_serves(AROUND, [NEAR_FLIGHT], track(), players(50, feet)) == AROUND


def test_a_ball_knocked_over_to_a_server_who_is_already_lined_up_adds_nothing():
    calls = [call(20.0, "p1"), call(50.0 + MIN_APART_S + 1, "p3", formation_start_t=49.0)]
    assert add_ball_serves(calls, [NEAR_FLIGHT], track(), players(50, NEAR_SERVES)) == calls


def test_a_run_whose_serves_have_no_ball_gets_none_from_the_ball():
    """`build_games` keeps all of such a game's serves. One with a ball would drop the others."""
    calls = [replace(c, no_ball=True) for c in AROUND]
    assert add_ball_serves(calls, [NEAR_FLIGHT], track(), players(50, NEAR_SERVES)) == calls


def test_a_flight_outside_the_games_serves_adds_nothing():
    early = replace(NEAR_FLIGHT, start_t=5.0, cross_t=5.5)
    assert add_ball_serves(AROUND, [early], track(), players(5, NEAR_SERVES)) == AROUND


def test_a_flight_with_nobody_named_adds_nothing():
    """Without an id nobody knows which team stands in which half."""
    feet = [(None, NEAR_SERVER), (None, NEAR_PARTNER), (None, FAR_RECEIVER), (None, FAR_FRONT)]
    assert add_ball_serves(AROUND, [NEAR_FLIGHT], track(), players(50, feet)) == AROUND


def test_two_flights_close_together_add_one_serve():
    gap = (PAUSE_S + MIN_APART_S) / 2
    second = replace(NEAR_FLIGHT, start_t=50 + gap, cross_t=50.5 + gap)
    table = players(50, NEAR_SERVES, seconds=4 * MIN_APART_S)
    assert len(add_ball_serves(AROUND, [second], track(), table)) == 3
    assert len(add_ball_serves(AROUND, [NEAR_FLIGHT, second], track(), table)) == 3


@pytest.mark.parametrize("setup", SETUPS)
def test_a_missed_serve_is_added_from_the_ball_and_player_tracks(setup):
    camera = looking_at(**SETUPS[setup])
    ball = seen(camera, flight_path(NEAR_SERVER, (5.0, 8.0), 50.0))
    calls = add_ball_serves(AROUND, find_flights(ball, camera), ball, players(50, NEAR_SERVES))
    assert [c.t for c in calls] == [20.0, pytest.approx(50.0, abs=0.5), 80.0]
    assert (calls[1].half, calls[1].side, calls[1].server_known) == ("near", "right", False)


@pytest.mark.parametrize("setup", SETUPS)
def test_a_ball_played_in_a_long_gap_makes_the_winner_doubtful(setup):
    """The serve at 50 s isn't added here, so the rally at 20 s gets its winner from 80 s."""
    camera = looking_at(**SETUPS[setup])
    rally = flight_path(NEAR_SERVER, (5.0, 8.0), 20.0)
    missed = [
        flight_path(NEAR_SERVER, (5.0, 8.0), 50.0),
        flight_path(FAR_SERVER, (14.0, 34.0), 53.0),
    ]
    confs = []
    for paths in ([rally], [rally, *missed]):
        ball = seen(camera, *paths)
        flights = find_flights(ball, camera)
        (game,) = build_games(AROUND, CLOCK, ball.t, last_t=float(CLOCK[-1]), flights=flights)
        confs.append((game.rallies[0].winner_team, game.rallies[0].conf))
    (sure, high), (doubtful, low) = confs
    assert sure is not None and sure == doubtful
    assert high >= 0.5 > low
