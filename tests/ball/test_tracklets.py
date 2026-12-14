"""Linking blobs into flights, where a drawn clip is too small to show the sizes that matter."""

import numpy as np

from dinkdata.ball.blobs import Blobs
from dinkdata.ball.tracklets import link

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
