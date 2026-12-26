"""What the trained spotter sees of each frame (DESIGN 6.7): how the ball moves around it.

Each frame gets one row of numbers, the inputs, from the ball's sure rows up to `REACH` frames on
each side. A curve is fitted to the nearest sure rows before the frame and another to those after
it. Where they disagree, something touched the ball. The inputs also hold the ball's velocity over
each step around the frame. An input that the track can't give is NaN, which the trees read as
"missing".

Lengths are in ball widths and times come from the frame timestamps, so a velocity is in ball
widths a second. Left and right are swapped where needed so that the ball always arrives moving
right, because a rally and its mirror image hold the same events.

A new group of inputs goes in `frame_inputs`, with its names in `INPUT_NAMES`. A model records the
names it was trained on, and one with other names is refused. So an input that is computed in a
new way needs a new name.
"""

from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from dinkdata.ball.flights import MEET
from dinkdata.contracts.tables import column
from dinkdata.events.spot import KICK_S, MIN_SIDE_POINTS, sure_rows
from dinkdata.events.view import CourtView

REACH = 10
"""Frames looked at on each side of the one judged (DESIGN 6.7)."""
SIDE_POINTS = 6
"""Each side's curve uses up to this many sure rows, the nearest ones. It is as many as the rule
spotter uses, which counts the frame itself and SIDE_FRAMES more."""
AROUND = (-2, -1, 1, 2)
"""The neighbours whose kick and miss a frame also sees, to tell the event from the frames beside
it."""

_CURVES = (
    "in_vx",
    "in_vy",
    "out_vx",
    "out_vy",
    "in_speed",
    "out_speed",
    "kick_x",
    "kick_y",
    "kick",
    "miss",
)
INPUT_NAMES: tuple[str, ...] = (
    *_CURVES,
    *(f"{name}{k:+d}" for name in ("kick", "miss") for k in AROUND),
    *(f"step_{axis}{k:+d}" for axis in ("vx", "vy") for k in range(1 - REACH, REACH + 1)),
)
"""`in` is before the frame and `out` after it. `kick` is how far apart the two curves get
`KICK_S` after the frame, and `miss` how far apart they are at the frame. `step_vx+1` is the
velocity from the frame to the next one."""


@dataclass(frozen=True)
class FrameInputs:
    """The inputs of each row of a ball.parquet table."""

    xy: np.ndarray
    """(N, 2): the ball's pixel where it was seen, or where the curves from both sides meet within
    `MEET` ball widths. NaN elsewhere, because one curve alone soon runs off the real path."""
    values: np.ndarray
    """(N, len(INPUT_NAMES))."""


def frame_inputs(ball: pa.Table, view: CourtView) -> FrameInputs:
    times = column(ball, "t")
    sure = sure_rows(ball)
    xy = np.column_stack([column(ball, "x"), column(ball, "y")]).astype(float)
    xy[~sure] = np.nan
    before = _side(times, xy, range(0, -REACH - 1, -1))
    after = _side(times, xy, range(0, REACH + 1))

    # Good enough to size the ball, also where only one curve reaches.
    place = np.where(np.isfinite(xy), xy, _mean(before[0], after[0]))
    width = np.full(len(place), np.nan)
    known = np.isfinite(place).all(axis=1)
    width[known] = view.ball_width(place[known])

    def widths(pixels: np.ndarray) -> np.ndarray:
        return pixels / width[:, None]

    v_in, v_out = widths(before[1]), widths(after[1])
    arrives = np.where(np.isfinite(v_in[:, 0]), v_in[:, 0], v_out[:, 0])
    to_right = np.where(arrives < 0, -1.0, 1.0)
    v_in[:, 0] *= to_right
    v_out[:, 0] *= to_right
    change = (v_out - v_in) * KICK_S
    kick = np.linalg.norm(change, axis=1)
    miss = np.linalg.norm(widths(after[0] - before[0]), axis=1)
    curves = [
        *v_in.T,
        *v_out.T,
        np.linalg.norm(v_in, axis=1),
        np.linalg.norm(v_out, axis=1),
        *change.T,
        kick,
        miss,
    ]
    around = [_shifted(values, k) for values in (kick, miss) for k in AROUND]
    step = np.full_like(xy, np.nan)
    step[1:] = np.diff(xy, axis=0) / np.diff(times)[:, None]
    steps = []
    for axis, sign in ((0, to_right), (1, 1.0)):
        for k in range(1 - REACH, REACH + 1):
            steps.append(_shifted(step[:, axis], k) * sign / width)
    seen = np.isfinite(xy).all(axis=1)
    placed = np.where((seen | (miss <= MEET))[:, None], place, np.nan)
    return FrameInputs(placed, np.column_stack([*curves, *around, *steps]))


def _side(times: np.ndarray, xy: np.ndarray, offsets: range) -> tuple[np.ndarray, np.ndarray]:
    """Each row's position and velocity, in pixels and seconds, from a quadratic through its
    nearest `SIDE_POINTS` sure rows among `offsets`, which go outward. NaN with fewer than
    `MIN_SIDE_POINTS` of them, and a line with just that many."""
    dt = np.column_stack([_shifted(times, k) for k in offsets]) - times[:, None]
    near = np.stack([_shifted(xy, k) for k in offsets], axis=1)
    used = np.isfinite(near).all(axis=2)
    used &= np.cumsum(used, axis=1) <= SIDE_POINTS
    count = used.sum(axis=1)
    dt = np.where(used, dt, 0.0)
    square = np.where((count > MIN_SIDE_POINTS)[:, None], dt**2, 0.0)
    terms = np.stack([used.astype(float), dt, square], axis=2)
    fit = np.linalg.pinv(terms) @ np.where(used[..., None], near, 0.0)
    fit[count < MIN_SIDE_POINTS] = np.nan
    return fit[:, 0], fit[:, 1]


def _shifted(values: np.ndarray, k: int) -> np.ndarray:
    """`values` of the row `k` later, NaN past either end."""
    out = np.full_like(values, np.nan, dtype=float)
    if abs(k) >= len(values):
        return out
    if k >= 0:
        out[: len(values) - k] = values[k:]
    else:
        out[-k:] = values[:k]
    return out


def _mean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The mean of two positions, or the one that isn't NaN."""
    a, b = np.where(np.isfinite(a), a, b), np.where(np.isfinite(b), b, a)
    return (a + b) / 2
