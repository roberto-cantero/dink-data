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


@pytest.mark.parametrize("landing_ft_s", [4.0, 5.0, 6.0])
@pytest.mark.parametrize("count", [10, 14])
def test_a_soft_bounce_inside_one_flight_does_not_make_it_look_level(landing_ft_s, count):
    """One curve through a bounce bends up, but the ball falls on both sides of it."""
    t = np.arange(count) / 30
    since = t - t[count // 2]
    speed = np.where(since < 0, landing_ft_s, -0.7 * landing_ft_s)
    down = (speed * since + 32.2 * since**2 / 2) / BALL_FT * BALL_PX
    ball = [one_blob(300 + 12 * k, 400 + y, BALL_PX) for k, y in enumerate(down)]
    assert sum(len(flight.frames) for flight in link(ball, t)) >= count - 2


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
