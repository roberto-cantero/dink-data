"""When a serve is hit, from the ball (DESIGN 6.6 steps 7 and 9, K6)."""

import numpy as np
import pytest

from dinkdata.contracts.ball import BALL, BallRow
from dinkdata.players.serve_time import (
    AWAY_BOXES,
    FLIGHT_GAP_S,
    HIT_LEAD_S,
    NEAR_BOXES,
    SAME_RALLY_S,
    SEARCH_BEFORE_S,
    BallSeen,
    ServerView,
    ServeTime,
    ball_hits,
    ball_seen,
    serve_time,
)

BOX = (100.0, 200.0, 140.0, 300.0)
"""The server's box, 100 px tall, so a box height is 100 px here."""
IN_HAND = (120.0, 250.0)


def frame_of(t: float) -> int:
    """Ten frames a second in these tables, so frame i is at i / 10 s here only."""
    return round(t * 10)


def view(t: float) -> ServerView:
    return ServerView(t=t, box=BOX)


def views(start: float = 0.0, end: float = 4.0) -> list[ServerView]:
    return [view(round(t, 3)) for t in np.arange(start, end + 1e-9, 0.1)]


CLOCK = np.round(np.arange(0.0, 10.0, 0.1), 3)
"""Every ball.parquet row's t, seen or not."""


def seen(points: list[tuple[float, float, float]]) -> BallSeen:
    """Ball detections as (t, x, y)."""
    return BallSeen(
        frame=np.array([frame_of(p[0]) for p in points], dtype=np.int64),
        t=np.array([p[0] for p in points], dtype=np.float64),
        x=np.array([p[1] for p in points], dtype=np.float64),
        y=np.array([p[2] for p in points], dtype=np.float64),
        clock_frame=np.array([frame_of(t) for t in CLOCK], dtype=np.int64),
        clock_t=CLOCK,
    )


STEP = 100.0 * (NEAR_BOXES + AWAY_BOXES)
"""How far a flight moves up the picture every 0.1 s, so its second row has left the server."""
AWAY_Y = 200.0 - STEP
"""A ball here is already out of the server's reach."""


def flight(start: float, first_y: float = 150.0, n: int = 6) -> list[tuple[float, float, float]]:
    """A ball flying up the picture away from the server, every 0.1 s from `start`. At y 150 it
    is half a box height above the box, so still near the server."""
    return [(round(start + k * 0.1, 3), 120.0, first_y - k * STEP) for k in range(n)]


def test_the_hit_is_the_last_ball_in_the_servers_hand_before_it_flies_away():
    ball = seen([(1.0, *IN_HAND), (1.1, *IN_HAND), *flight(1.2, first_y=AWAY_Y)])
    assert ball_hits(views(), ball, 0.0, 4.0) == [(11, 1.1)]


def test_a_flight_first_seen_just_off_the_paddle_is_timed_there():
    """The tracker often misses the ball next to a player, so the flight's first row is the hit."""
    ball = seen(flight(2.0))
    assert ball_hits(views(), ball, 0.0, 4.0) == [(20, 2.0)]


def test_a_ball_bounced_in_the_servers_hand_is_not_a_serve():
    ball = seen(
        [(round(t, 3), 120.0, 250.0 + 40 * (k % 2)) for k, t in enumerate(np.arange(1, 3, 0.1))]
    )
    assert ball_hits(views(), ball, 0.0, 4.0) == []


def test_a_ball_far_from_the_server_is_not_their_serve():
    far = 140.0 + 100.0 * (NEAR_BOXES + 1)
    ball = seen([(round(1.0 + k * 0.1, 3), far, 100.0 - k * STEP) for k in range(6)])
    assert ball_hits(views(), ball, 0.0, 4.0) == []


def test_a_flight_broken_by_a_long_gap_doesnt_leave_the_server():
    ball = seen([(1.0, *IN_HAND), *flight(round(1.0 + FLIGHT_GAP_S + 0.2, 3), first_y=AWAY_Y)])
    assert ball_hits(views(), ball, 0.0, 4.0) == []


def test_a_ball_before_the_formation_starts_is_the_last_rally():
    ball = seen([*flight(0.5), *flight(2.5)])
    assert ball_hits(views(), ball, 1.0, 4.0) == [(25, 2.5)]


def test_a_flight_that_leaves_after_the_formation_ends_still_counts_if_it_starts_inside():
    ball = seen(flight(3.9))
    assert ball_hits(views(), ball, 0.0, 4.0) == [(39, 3.9)]
    assert ball_hits(views(), seen(flight(4.2)), 0.0, 4.0) == []


def test_a_ball_held_until_after_the_formation_ends_is_not_timed_after_it():
    """The serve time stays inside its formation, so it can't pass the next serve's."""
    held = [(round(t, 3), *IN_HAND) for t in np.arange(3.8, 4.25, 0.1)]
    ball = seen([*held, *flight(4.3, first_y=AWAY_Y)])
    assert ball_hits(views(), ball, 0.0, 4.0) == []


def test_every_flight_that_leaves_the_server_is_a_hit():
    ball = seen([*flight(1.0), (2.5, *IN_HAND), *flight(2.6)])
    assert ball_hits(views(), ball, 0.0, 4.0) == [(10, 1.0), (26, 2.6)]


def picked(starts: list[float], trips: list[float], end: float = 8.0) -> float:
    """The flight `serve_time` takes for the serve, of flights that leave the server at `starts`."""
    ball = seen([p for t in starts for p in flight(t)])
    when = serve_time(views(end=end), ball, start_t=0.0, end_t=end, formation=(5, 0.5), trips=trips)
    assert when.source == "ball"
    return round(when.t + HIT_LEAD_S, 3)


def test_a_ball_bounced_before_the_serve_is_not_the_serve():
    """Only the serve goes over the net."""
    assert picked([1.0, 4.0], trips=[4.1]) == 4.0
    assert picked([1.0, 4.0, 6.0], trips=[4.1]) == 4.0


def test_a_bounce_just_before_the_serve_doesnt_take_its_trip():
    """Both flights are close to the start of the one trip, and the nearer one is the serve."""
    ball = seen([*flight(3.6, n=2), *flight(4.0)])
    assert ball_hits(views(end=8.0), ball, 0.0, 8.0) == [(36, 3.6), (40, 4.0)]
    when = serve_time(views(end=8.0), ball, start_t=0.0, end_t=8.0, formation=(5, 0.5), trips=[4.0])
    assert when.frame == 40 - round(HIT_LEAD_S * 10)


def test_a_ball_sent_back_over_the_net_long_before_the_serve_is_not_the_serve():
    late = round(1.0 + SAME_RALLY_S + 0.5, 3)
    assert picked([1.0, late], trips=[1.0, late]) == late


def test_the_servers_next_shot_in_the_rally_is_not_the_serve():
    third = round(2.0 + SAME_RALLY_S - 0.5, 3)
    fifth = round(third + SAME_RALLY_S - 0.5, 3)
    assert picked([2.0, third], trips=[2.0, third]) == 2.0
    assert picked([2.0, third, fifth], trips=[2.0, third, fifth], end=9.0) == 2.0


def test_the_last_flight_is_the_serve_when_none_is_seen_over_the_net():
    assert picked([1.0, 4.0], trips=[]) == 4.0


def test_the_ball_beats_the_formation():
    timing = {"start_t": 0.0, "end_t": 4.0, "formation": (5, 0.5)}
    assert serve_time(views(), seen(flight(2.0)), **timing).source == "ball"
    assert serve_time(views(), seen([]), **timing) == ServeTime(5, 0.5, "formation")
    assert serve_time(views(), None, **timing) == ServeTime(5, 0.5, "formation")


def test_the_hit_comes_a_lead_before_the_flight_leaves_the_server():
    """The tracker often misses the ball next to the player, so the hit is put earlier, on a
    real frame of the ball table."""
    lead_frames = round(HIT_LEAD_S * 10)
    when = serve_time(views(), seen(flight(2.0)), start_t=0.0, end_t=4.0, formation=(5, 0.5))
    assert when.frame == 20 - lead_frames
    assert when.t == pytest.approx(CLOCK[20 - lead_frames])


def test_the_ball_is_looked_for_a_little_before_the_formation():
    within = SEARCH_BEFORE_S / 2
    when = serve_time(views(2.0, 6.0), seen(flight(2.0 - within)), start_t=2.0, end_t=6.0,
                      formation=(30, 3.0))  # fmt: skip
    assert when.source == "ball"
    assert when.t < 2.0


def test_two_serves_never_share_a_flight():
    """Nothing at or before the previous formation's end counts, nor does the lead reach it."""
    ball = seen(flight(2.0))
    timing = {"start_t": 2.5, "end_t": 6.0, "formation": (35, 3.5)}
    assert serve_time(views(2.5, 6.0), ball, **timing, not_before=2.0).source == "formation"
    when = serve_time(views(2.5, 6.0), ball, **timing, not_before=1.95)
    assert (when.frame, when.source) == (20, "ball")


def test_only_real_ball_detections_count():
    def ball(t, visible=True, conf=0.9, interpolated=False):
        xy = (5.0, 5.0) if visible else (None, None)
        return BallRow(frame=frame_of(t), t=t, x=xy[0], y=xy[1], visible=visible, conf=conf,
                       interpolated=interpolated, peaks=[])  # fmt: skip

    table = BALL.table(
        [
            ball(1.0),
            ball(1.1, interpolated=True),
            ball(1.2, visible=False, conf=0.8),
            ball(1.3, conf=0.2),
            ball(1.4),
        ]  # fmt: skip
    )
    found = ball_seen(table)
    assert list(found.t) == [1.0, 1.4]
    assert list(found.frame) == [10, 14]
    assert list(found.x) == pytest.approx([5.0, 5.0])
    assert list(found.clock_frame) == [10, 11, 12, 13, 14]
    assert found.frame_at(1.25) == (12, 1.2)
