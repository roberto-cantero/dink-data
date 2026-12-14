"""Linking blobs into flights, where a drawn clip is too small to show the sizes that matter."""

import numpy as np

from dinkdata.ball.blobs import Blobs
from dinkdata.ball.tracklets import link
from dinkdata.ball.view import BALL_FT

BALL_PX, ARM_PX = 20.0, 70.0


def one_blob(x: float, y: float, size: float) -> Blobs:
    return Blobs(np.array([[x, y]]), np.array([size]), np.array([100.0]))


def test_a_flight_ends_at_a_player_instead_of_joining_their_arm():
    """A slowing ball reaches a player, and from then on the only blob there is their arm. With
    the arm's slow frames in it, the whole flight would be too slow to be a ball."""
    t = np.arange(40) / 30
    ball = [one_blob(1400 - 60 * k + 3.2 * k * k, 200 - 2 * k, BALL_PX) for k in range(9)]
    arm = [one_blob(1122 + (k % 3), 184, ARM_PX) for k in range(31)]
    (flight,) = link([*ball, *arm], t)
    assert flight.frames == list(range(9))


def test_a_head_that_crosses_the_picture_is_not_a_flight_because_it_does_not_fall():
    """As fast, as long and as smooth as a ball, but level. A ball's path bends down."""
    t = np.arange(20) / 30
    head = [one_blob(300 + 12 * k, 200 + (k % 2), BALL_PX) for k in range(20)]
    gravity_px = 32.2 / BALL_FT * BALL_PX
    ball = [
        one_blob(300 + 12 * k, 200 + gravity_px * s * (s - 0.6) / 2, BALL_PX)
        for k, s in enumerate(t)
    ]
    assert link(head, t) == []
    assert len(link(ball, t)) == 1
