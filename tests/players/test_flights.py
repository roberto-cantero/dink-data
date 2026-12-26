"""Trips of the ball from behind a baseline over the net (DESIGN 6.6 step 7, #263)."""

import numpy as np
import pytest

from dinkdata.court.floor import court_to_image
from dinkdata.players.flights import find_flights
from dinkdata.players.serve_time import BallSeen
from tests.court.cameras import HEIGHT, SETUPS, WIDTH, looking_at

CLOCK = np.round(np.arange(0, 300, 1 / 30), 4)
"""Every frame's t. Real recordings drop frames, so the code only ever looks times up."""

NEAR_SERVER, FAR_SERVER = (15.0, 45.0), (5.0, -1.0)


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


@pytest.mark.parametrize("setup", SETUPS)
def test_a_flights_x_is_where_the_ball_crosses_the_baseline(setup):
    """Track pixels start at the picture's corner, as in `court.floor`, so nothing is added."""
    camera = looking_at(**SETUPS[setup])
    path = [(10.0, 15.0, 44.0, 3.0), (10.3, 10.0, 8.0, 6.0)]
    (flight,) = find_flights(seen(camera, path), camera)
    assert flight.x == pytest.approx(15.0, abs=1e-6)
