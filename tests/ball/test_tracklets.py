"""Linking blobs into flights, where a drawn clip is too small to show the sizes that matter."""

import numpy as np
import pytest

from dinkdata.ball.blobs import Blobs
from dinkdata.ball.tracklets import link
from dinkdata.ball.view import BALL_FT
from dinkdata.court.floor import court_to_image
from tests.court.drawn import camera as drawn_camera
from tests.court.drawn import size

BALL_PX, ARM_PX = 20.0, 70.0


def one_blob(x: float, y: float, width: float) -> Blobs:
    return Blobs(np.array([[x, y]]), np.array([width]), np.array([100.0]))


@pytest.mark.xfail(strict=True, reason="K14: no size gate, so a flight can run on into an arm")
def test_a_flight_ends_at_a_player_instead_of_joining_their_arm():
    """A slowing ball reaches a player, and from then on the only blob there is their arm. With
    the arm's slow frames in it, the whole flight would be too slow to be a ball."""
    t = np.arange(40) / 30
    ball = [one_blob(1400 - 60 * k + 3.2 * k * k, 200 - 2 * k, BALL_PX) for k in range(9)]
    arm = [one_blob(1122 + (k % 3), 184, ARM_PX) for k in range(31)]
    (flight,) = link([*ball, *arm], t)
    assert flight.frames == list(range(9))


@pytest.mark.xfail(strict=True, reason="K14: no fall rule, so a fast level head is a flight")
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


def test_a_smash_away_from_a_low_camera_is_a_flight_though_its_path_bends_up():
    """Above the camera's height, a ball that flies away drops towards the horizon ever slower."""
    camera = drawn_camera("dtl_low", 1.0)
    t = np.arange(14) / 30
    points = np.column_stack([10 + 0 * t, 30 - 60 * t, 8 - 10 * t - 32.2 * t**2 / 2])
    xy = court_to_image(camera, points, video_size=size(camera))
    width = 2 * np.linalg.norm(
        court_to_image(camera, points + [BALL_FT / 2, 0, 0], video_size=size(camera)) - xy, axis=1
    )
    smash = [one_blob(x, y, w) for (x, y), w in zip(xy, width, strict=True)]
    assert [flight.frames for flight in link(smash, t)] == [list(range(14))]


def test_a_flight_does_not_jump_a_long_run_of_dropped_frames():
    """After a gap longer than MAX_MISS_S, a blob on the old curve starts a new flight."""
    t = np.concatenate([np.arange(10) / 30, 0.8 + np.arange(10) / 30])
    ball = [one_blob(300 + 600 * s, 200 + 300 * s, BALL_PX) for s in t]
    assert [flight.frames for flight in link(ball, t)] == [list(range(10)), list(range(10, 20))]
