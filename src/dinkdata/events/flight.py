"""Where the ball can be at a touch that has no place on the floor (DESIGN 6.8, #352).

A ball that hits a wall, or lands out of view, has no floor point, so the court mapping can't say
where it was. Its flight can. One flight in 3D is fitted to the ball's sure detections since the
last hit: where it started, how fast it went, gravity, and a small steady push that stands for the
air's drag. Each detection only says which line from the camera the ball is on. No detection is
mapped to the floor.

The fit is linear, so it also gives how far off it can be. At the time of the touch that gives a
spread of places. A place counts only where a ball can touch something: near the floor, or at any
height where a wall can stand. The shares of the places that count say whether the ball was still on
the hitter's side, or past the net and outside the lines. When neither is clear, the touch says
nothing.
"""

import math
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
import pyarrow as pa

from dinkdata.ball.view import BALL_FT
from dinkdata.contracts.tables import column
from dinkdata.court.floor import rotation, undistort
from dinkdata.court.zones import CENTRE_X, LENGTH, NET_Y, WIDTH, Half
from dinkdata.events.inputs import sure_rows
from dinkdata.events.view import CourtView

Box = tuple[float, float, float, float]
"""The lines a shot must land in, as x0, x1, y0, y1."""

G = 32.17
"""Gravity in ft/s^2."""
AFTER_HIT = 2
"""Frames after the hit before the flight counts, because a hit's frame can be this far off."""
LEAST_SEEN = 5
"""Fewer detections than this fit any flight."""
FIT_STEPS = 5
"""The fit runs this often, because how far off a detection is depends on the ball's depth."""
NEAREST_FT = 3.0
"""A flight that comes nearer to the camera than this isn't a real one."""
WORST_FIT = 2.0
"""How many times farther off than expected the detections may be before they aren't one flight."""
FLOOR_FT = 1.0
"""A ball this near the floor can be touching it."""
WALL_FT = 3.0
"""Walls, fences and ledges stand at least this far outside the lines."""
AIR = 0.2
"""What a place in the air counts beside one near the floor. A ball within FLOOR_FT of the floor is
2 ft or less from touching it, but a wall can stand anywhere in about 10 ft. Without this, a ball
that was hardly seen reads as `out`, because there is more room in the air outside the lines."""
START = np.array([CENTRE_X, 15.0, 3.0])
START_SD = np.array([8.0, 9.0, 2.0])
"""Where a ball is hit: across the court, from the net on the hitter's half, and above the floor."""
LEAST_REAL = 0.05
"""When fewer of the places than this can be a touch, the flight doesn't explain it."""
SPEED_SD = np.array([60.0, 60.0, 25.0])
"""Feet a second. The ball can go any way, so a flight that wasn't seen says nothing."""
SEED = 0
DRAWS = 1000
"""How many places stand for where the ball can be, and the seed they are drawn with."""
_DRAWS = np.random.default_rng(SEED).standard_normal((DRAWS, 3))


@dataclass(frozen=True)
class WallRule:
    """The settings of reading an end from the ball's flight. They were picked on the 10 silver
    games. Leaving out one camera at a time picks the same ones for 7 of the 10 (#352)."""

    ball_widths: float = 2.0
    """How far off a detection usually is, in widths of a ball at the middle of the court."""
    drift_ft_s2: float = 20.0
    """How strong the steady push usually is, in each direction."""
    clear: float = 0.7
    """The least share of the places that must say `out`, or `unreturned`."""


def wall_rule_name(rule: WallRule) -> str:
    """The rule's settings and every number named in capitals in this module, for `wall_rule.txt`.
    The court's sizes that it imports are among them. All of them decide the ends, so a run whose
    file says something else makes its events again. `_DRAWS` is left out because SEED and DRAWS
    give it.

    Numbers used through other modules' functions aren't listed, such as `REAL_DETECTION_CONF` in
    `sure_rows`. That one decides the candidates and the rallies too, with or without this rule."""
    fixed = {name: value for name, value in globals().items() if name.isupper() and name[0] != "_"}
    return f"{rule} with " + ", ".join(
        f"{name}={value.tolist() if isinstance(value, np.ndarray) else value}"
        for name, value in fixed.items()
    )


@dataclass(frozen=True)
class Touch:
    """The shares of the places where the ball can be at a touch. They add up to 1."""

    own: float
    """On the hitter's side of the net."""
    outside: float
    """Past the net and outside the lines."""
    inside: float
    """Past the net and inside the lines."""


class Flights:
    """The ball's flights in one recording."""

    def __init__(self, ball: pa.Table, view: CourtView, rule: WallRule) -> None:
        self._rule = rule
        self._times = column(ball, "t")
        self._frames = column(ball, "frame")
        self._rows = np.flatnonzero(sure_rows(ball))
        self.touch = cache(self._touch)
        self._rays = None
        camera = view.camera
        if camera is None:
            return
        xy = np.column_stack([column(ball, "x"), column(ball, "y")]).astype(float)[self._rows]
        lens = camera.intrinsics
        rays = undistort(camera, (xy - (lens.cx, lens.cy)) / (lens.fx, lens.fy))
        known = np.isfinite(rays).all(axis=1)
        self._rows, self._rays = self._rows[known], rays[known]
        # The camera's third axis points into the floor, and a flight counts height upward.
        self._turn = rotation(camera.rotation) * np.array([1.0, 1.0, -1.0])
        self._shift = np.asarray(camera.translation, dtype=float)
        self._middle = float((self._turn @ (CENTRE_X, NET_Y, 0.0) + self._shift)[2])

    def _touch(self, hit: int, frame: int, half: Half, box: Box) -> Touch | None:
        """Where the ball was at `frame`, after a hit at `hit` from `half` that must land in
        `box`. None when the flight doesn't show it clearly."""
        fitted = self._fit(hit, frame, half)
        if fitted is None:
            return None
        x, y, height = fitted.T
        x0, x1, y0, y1 = box
        past = y < NET_Y if half == "near" else y > NET_Y
        inside = past & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        beyond = np.maximum.reduce([-x, x - WIDTH, -y, y - LENGTH])
        real = (height >= -FLOOR_FT) & ((height <= FLOOR_FT) | (beyond >= WALL_FT))
        if real.mean() < LEAST_REAL:
            return None
        weight = np.where(height <= FLOOR_FT, 1.0, AIR) * real
        own, landed = (float(weight[at].sum() / weight.sum()) for at in (~past, inside))
        touch = Touch(own, 1.0 - own - landed, landed)
        return touch if max(touch.own, touch.outside) >= self._rule.clear else None

    def _fit(self, hit: int, frame: int, half: Half) -> np.ndarray | None:
        """(N, 3) places where the ball can be at `frame`: x, y and height in feet."""
        if self._rays is None:
            return None
        frames = self._frames[self._rows]
        used = (frames >= hit + AFTER_HIT) & (frames <= frame)
        if used.sum() < LEAST_SEEN:
            return None
        start_t, touch_t = self._times[np.searchsorted(self._frames, [hit, frame])]
        seconds = self._times[self._rows[used]] - start_t
        # The ball is on a detection's line when its sideways distance to it is 0, in two
        # directions. How many feet a detection is off by grows with the ball's depth.
        rays = self._rays[used]
        away = self._turn[None, :2] - rays[:, :, None] * self._turn[None, 2:]
        offset = rays * self._shift[2] - self._shift[:2]
        fall = -G * seconds**2 / 2
        offset = offset - away[:, :, 2] * fall[:, None]
        terms = _terms(seconds)
        a = np.concatenate([away * k[:, None, None] for k in terms], axis=2).reshape(-1, 9)
        b = offset.reshape(-1)
        deep = np.concatenate([self._turn[None, 2] * k[:, None] for k in terms], axis=1)
        deep_from = self._shift[2] + self._turn[2, 2] * fall

        side = 1.0 if half == "near" else -1.0
        mean = np.zeros(9)
        mean[:3] = START[0], NET_Y + side * START[1], START[2]
        sd = np.concatenate([START_SD, SPEED_SD, np.full(3, self._rule.drift_ft_s2)])
        found, spread, miss = mean, np.diag(sd**2), math.inf
        depth = np.full(len(seconds), self._middle)
        for _ in range(FIT_STEPS):
            error = np.repeat(self._rule.ball_widths * BALL_FT * depth / self._middle, 2)
            a_e, b_e = a / error[:, None], (b - a @ mean) / error
            spread = np.linalg.inv(a_e.T @ a_e + np.diag(1 / sd**2))
            found = mean + spread @ (a_e.T @ b_e)
            miss = math.sqrt(np.mean((a_e @ (found - mean) - b_e) ** 2))
            depth = deep @ found + deep_from
            if depth.min() < NEAREST_FT:
                return None  # at the camera itself, any detections look like a flight
        if miss > WORST_FIT:
            return None

        at = np.concatenate([np.eye(3) * k for k in _terms(touch_t - start_t)], axis=1)
        place = at @ found + np.array([0, 0, -G * (touch_t - start_t) ** 2 / 2])
        root = np.linalg.cholesky(at @ spread @ at.T)
        return place + _DRAWS @ root.T


def _terms(seconds: Any) -> tuple[Any, Any, Any]:
    """What a flight's start, speed and push each count for after `seconds`."""
    return seconds * 0 + 1.0, seconds, seconds**2 / 2
