"""Trips of the ball from behind a baseline over the net (DESIGN 6.6 step 7, #263). Owner: Marti.

A serve starts such a trip, and so does any other ball sent over the net from the back of the
court, in play or between rallies. `serve_time` uses them to tell the serve from a bounced ball,
`ball_serves` finds missed serves among them, and `build_games` reads a missed serve from several of
them in one gap.

A ball in the air has no court position (docs/COURT.md), so nothing here gives it one. A sighting
only fixes a sight line: the line from the camera through that pixel. The tests compare that line
with two upright planes across the court. Where it hits the floor before the net, the ball is on
the near side. Where it passes over the net's tape, the ball is on the far side or high up. Where
it crosses a baseline's plane at hand height, inside the court's width or just beside it, the ball
can be in a server's hand. All limits are in feet, so they hold for any picture size.

From a low camera, a low ball in mid-court has the same sight line as one at the baseline. So some
trips there start further in than they read, and `ball_serves` needs its second sign.
"""

from dataclasses import dataclass

import numpy as np

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.court.floor import rotation, undistort
from dinkdata.court.keypoints import NET_HEIGHT_CENTRE
from dinkdata.court.zones import LENGTH, NET_Y, WIDTH, Half, other_half
from dinkdata.players.serve_time import BallSeen

NEAR_HAND_FT = 4.0
"""The sight line of a ball at the near baseline crosses the baseline's plane below this."""
FAR_HAND_FT = 6.0
"""The same at the far baseline. It is higher, because the camera looks along the court and a far
ball just in front of the server still reads high."""
UNDER_FT = 0.5
"""A far ball may read this far under the floor at its baseline."""
BESIDE_FT = 6.0
"""How far outside the sidelines the ball may start."""
FLIGHT_S = 2.0
"""The longest trip, from its last sighting at the back to the first one over the net."""
FLIGHT_GAP_S = 0.8
"""The longest gap between two sightings of one trip, as in `serve_time`."""


@dataclass(frozen=True)
class Flight:
    """One trip of the ball from behind a baseline to the other side of the net."""

    start_t: float
    """The last sighting behind the baseline."""
    cross_t: float
    """The first sighting on the other side of the net."""
    half: Half
    """The half it starts from."""
    x: float
    """How far across the court the sight line of that last sighting crosses the baseline."""


def _sight_lines(ball: BallSeen, camera: CameraCalibration, y: float) -> tuple[np.ndarray, ...]:
    """Where each sighting's sight line meets the upright plane across the court at `y`: how far
    across and how high, in feet. NaN where it never does.

    A ball track holds no video size, so nothing here compares it with the calibration's. The
    players stage does that for the same run, and raises when they differ."""
    lens = camera.intrinsics
    pixels = np.column_stack([ball.x, ball.y])
    ideal = undistort(camera, (pixels - [lens.cx, lens.cy]) / [lens.fx, lens.fy])
    rot = rotation(camera.rotation)
    rays = np.column_stack([ideal, np.ones(len(ideal))]) @ rot
    centre = -rot.T @ np.asarray(camera.translation)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (y - centre[1]) / rays[:, 1]
        k = np.where(k > 0, k, np.nan)
        return centre[0] + k * rays[:, 0], -(centre[2] + k * rays[:, 2])


def net_sides(ball: BallSeen, camera: CameraCalibration) -> tuple[np.ndarray, np.ndarray]:
    """Which sightings are on the near side of the net, and which are on the far side or high up.
    A sighting whose line passes through the net is neither."""
    _, at_net = _sight_lines(ball, camera, NET_Y)
    return at_net < 0, at_net > NET_HEIGHT_CENTRE


def find_flights(ball: BallSeen, camera: CameraCalibration) -> list[Flight]:
    """Every trip from behind a baseline over the net, in time order."""
    if not len(ball.t):
        return []
    t = ball.t
    near_x, at_near = _sight_lines(ball, camera, LENGTH)
    far_x, at_far = _sight_lines(ball, camera, 0.0)
    near, far = net_sides(ball, camera)
    in_half = {"near": near, "far": far}

    def beside(x: np.ndarray) -> np.ndarray:
        return (x > -BESIDE_FT) & (x < WIDTH + BESIDE_FT)

    back = {
        "near": in_half["near"] & (at_near < NEAR_HAND_FT) & beside(near_x),
        "far": in_half["far"] & (at_far > -UNDER_FT) & (at_far < FAR_HAND_FT) & beside(far_x),
    }
    across = {"near": near_x, "far": far_x}
    found: list[Flight] = []
    for half in ("near", "far"):
        i = 0
        while i < len(t):
            if not back[half][i]:
                i += 1
                continue
            j, last = i + 1, i
            while j < len(t) and t[j] - t[j - 1] <= FLIGHT_GAP_S and t[j] - t[last] <= FLIGHT_S:
                if back[half][j]:
                    last = j  # still at the back, so the trip starts here at the earliest
                elif in_half[other_half(half)][j]:
                    x = float(across[half][last])
                    found.append(Flight(float(t[last]), float(t[j]), half, x))
                    break
                j += 1
            i = max(j, i + 1)
    return sorted(found, key=lambda f: f.start_t)
