"""What the trained spotter sees of each frame (DESIGN 6.7).

Each frame gets one row of numbers, the inputs, from up to `REACH` frames on each side. They come in
the groups of `GROUPS`, and a model can be trained on some of them:

- `motion`: how the ball moves. A curve is fitted to the nearest sure rows before the frame and
  another to those after it. Where they disagree, something touched the ball. The ball's velocity
  over each step around the frame is here too.
- `track`: whether the tracker saw the ball, filled it in or lost it, and how long ago it saw it.
- `conf`: how sure the tracker is.
- `court`: where the ball would be if it were on the floor, on which side of the net that point is,
  and whether the ball is in the picture of the net. That point is only the ball's place at a
  bounce. In the air the ball is nearer to the camera (docs/COURT.md), so nothing may read these
  as its position.
- `players`: how far the ball is from each player's nearer wrist in the picture, and how fast that
  wrist moves. A run's names say nothing about who hits, so the players come in order of distance.

`hitter` holds the inputs that tell which player hit the ball: one row for each player, so the
model learns what a hitter looks like and never a name.

An input that can't be known is NaN, which the trees read as "missing". That is so for a ball the
track can't place, the whole `court` group without a camera and the `players` group without
players.parquet.

Lengths are in ball widths or feet and times come from the frame timestamps, so a velocity is in
ball widths a second, or feet a second for a wrist. Left and right are swapped where needed so
that the ball always arrives moving right, because a rally and its mirror image hold the same
events.

A new input goes in `frame_inputs`, with its name in `GROUPS`. A model records the names it was
trained on, and one with names that aren't here is refused. So an input that is computed in a new
way needs a new name.
"""

from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pyarrow as pa

from dinkdata.ball import REAL_DETECTION_CONF
from dinkdata.ball.flights import MEET
from dinkdata.contracts.tables import column
from dinkdata.court.zones import NET_Y, WIDTH
from dinkdata.events.view import CourtView
from dinkdata.events.wrists import PLAYER_IDS, Wrists

_Curve = tuple[np.ndarray, np.ndarray]
"""Each row's position and velocity from one side's curve."""

REACH = 10
"""Frames looked at on each side of the one judged (DESIGN 6.7)."""
SIDE_POINTS = 6
"""Each side's curve uses up to this many sure rows, the nearest ones. A ball near the
camera bends with perspective, and over 10 frames a quadratic misses that bend by more than a ball
width. Over 5 it misses by a fraction."""
MIN_SIDE_POINTS = 3
"""Fewer points than this on a side give no velocity worth comparing."""
KICK_S = 0.1
"""A kick is how far apart the two sides' curves get this long after the frame."""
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
_WRIST_AROUND = (-6, -3, 3, 6)
"""Where a swing before or after the frame also shows. Players are sampled about every 0.1 s, 3
frames, so nearer ones say the same."""

Group = Literal["motion", "track", "conf", "court", "players"]
GROUPS: dict[Group, tuple[str, ...]] = {
    "motion": (
        *_CURVES,
        *(f"{name}{k:+d}" for name in ("kick", "miss") for k in AROUND),
        *(f"step_{axis}{k:+d}" for axis in ("vx", "vy") for k in range(1 - REACH, REACH + 1)),
    ),
    "track": ("filled", "lost", "seen_before_s", "seen_after_s"),
    "conf": ("conf_ball", *(f"conf_ball{k:+d}" for k in AROUND), "conf_lost"),
    "court": ("floor_from_sideline_ft", "floor_from_net_ft", "at_net"),
    "players": (
        *(f"{name}_{n}" for name in ("wrist_ft", "wrist_ft_s") for n in (1, 2, 3, 4)),
        *(f"wrist_ft_1{k:+d}" for k in _WRIST_AROUND),
    ),
}
"""`in` is before the frame and `out` after it. `kick` is how far apart the two curves get
`KICK_S` after the frame, and `miss` how far apart they are at the frame. `step_vx+1` is the
velocity from the frame to the next one.

`seen_before_s` and `seen_after_s` are the seconds to the nearest frame that saw the ball, 0 at one
that did. `conf_ball` is the tracker's `conf` that the ball is where it says, and `conf_lost` its
`conf` that there is no ball. Only one of them is known.

`floor_from_sideline_ft` is negative outside the sidelines. `floor_from_net_ft` is negative on the
far side of the net. `wrist_ft_1` belongs to the player whose wrist is nearest, and `wrist_ft_1-3`
is how near any wrist was 3 frames before."""


def input_names(groups: Collection[str]) -> tuple[str, ...]:
    """The names of the inputs in `groups`, in the order of `GROUPS`."""
    return tuple(name for group, names in GROUPS.items() if group in groups for name in names)


INPUT_NAMES = input_names(GROUPS)

_SHARED = ("in_vy", "out_vy", "floor_from_net_ft")
HITTER_NAMES: tuple[str, ...] = (
    "wrist_ft",
    "wrist_past_nearest_ft",
    "wrist_ft_s",
    *(f"wrist_ft{k:+d}" for k in _WRIST_AROUND),
    "player_from_net_ft",
    *_SHARED,
)
"""One player's inputs. `wrist_past_nearest_ft` is how much farther their wrist is than the nearest
one of the others, so it is negative for the nearest. Those in `_SHARED` are the ball's, the same
for all four: a ball that comes down the picture is on its way to a player on the near side."""


def hitter_names(groups: Collection[str]) -> tuple[str, ...]:
    """The names of one player's inputs when a spotter learns from `groups`. None without the
    players. Those in `_SHARED` stay only with the group they are from."""
    if "players" not in groups:
        return ()
    ball = input_names(groups)
    return tuple(name for name in HITTER_NAMES if name not in _SHARED or name in ball)


@dataclass(frozen=True)
class FrameInputs:
    """The inputs of each row of a ball.parquet table."""

    xy: np.ndarray
    """(N, 2): the ball's pixel where it was seen, or where the curves from both sides meet within
    `MEET` ball widths. NaN elsewhere, because one curve alone soon runs off the real path."""
    values: np.ndarray
    """(N, len(INPUT_NAMES))."""
    hitter: np.ndarray
    """(N, 4, len(HITTER_NAMES)): p1 to p4 as the run names them."""


def sure_rows(ball: pa.Table) -> np.ndarray:
    """Which rows of a ball.parquet table are real detections (`REAL_DETECTION_CONF`)."""
    return (
        column(ball, "visible")
        & ~column(ball, "interpolated")
        & (column(ball, "conf") >= REAL_DETECTION_CONF)
    )


def frame_inputs(ball: pa.Table, view: CourtView, wrists: Wrists | None) -> FrameInputs:
    times = column(ball, "t")
    sure = sure_rows(ball)
    xy = np.column_stack([column(ball, "x"), column(ball, "y")]).astype(float)
    xy[~sure] = np.nan
    before = _side(times, xy, range(0, -REACH - 1, -1))
    after = _side(times, xy, range(0, REACH + 1))

    # Good enough to size the ball and to look for a wrist, also where only one curve reaches.
    place = np.where(np.isfinite(xy), xy, _mean(before[0], after[0]))
    known = np.asarray(np.isfinite(place).all(axis=1))
    width = np.full(len(place), np.nan)
    width[known] = view.ball_width(place[known])

    motion, miss = _motion(times, xy, before, after, width)
    court = _court(view, place, known)
    players, hitter = _players(times, place, wrists)
    groups: dict[Group, np.ndarray] = {
        "motion": motion,
        "track": _track(ball, times),
        "conf": _conf(ball),
        "court": court,
        "players": players,
    }
    values = np.column_stack([groups[name] for name in GROUPS])
    shared = [values[:, INPUT_NAMES.index(n)] for n in _SHARED]
    each = np.repeat(np.column_stack(shared)[:, None], len(PLAYER_IDS), axis=1)

    seen = np.isfinite(xy).all(axis=1)
    placed = np.where((seen | (miss <= MEET))[:, None], place, np.nan)
    return FrameInputs(placed, values, np.concatenate([hitter, each], axis=2))


def _motion(
    times: np.ndarray, xy: np.ndarray, before: _Curve, after: _Curve, width: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The motion group, and `miss` on its own."""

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
    return np.column_stack([*curves, *around, *steps]), miss


def _track(ball: pa.Table, times: np.ndarray) -> np.ndarray:
    filled, lost = column(ball, "interpolated"), ~column(ball, "visible")
    at = np.where(filled | lost, np.nan, times)
    before = np.column_stack([_shifted(at, -k) for k in range(REACH + 1)])
    after = np.column_stack([_shifted(at, k) for k in range(REACH + 1)])
    # fmax and fmin skip NaN, and give NaN when no frame in reach saw the ball.
    since = times - np.fmax.reduce(before, axis=1)
    until = np.fmin.reduce(after, axis=1) - times
    return np.column_stack([filled, lost, since, until])


def _conf(ball: pa.Table) -> np.ndarray:
    conf, there = column(ball, "conf").astype(float), column(ball, "visible")
    of_ball = np.where(there, conf, np.nan)
    around = [_shifted(of_ball, k) for k in AROUND]
    return np.column_stack([of_ball, *around, np.where(there, np.nan, conf)])


def _court(view: CourtView, place: np.ndarray, known: np.ndarray) -> np.ndarray:
    out = np.full((len(place), len(GROUPS["court"])), np.nan)
    if view.camera is not None:
        floor = view.to_court(place[known])
        inside = np.minimum(floor[:, 0], WIDTH - floor[:, 0])
        out[known] = np.column_stack([inside, floor[:, 1] - NET_Y, view.at_net(place[known])])
    return out


def _players(
    times: np.ndarray, place: np.ndarray, wrists: Wrists | None
) -> tuple[np.ndarray, np.ndarray]:
    """The players group, and the players' own part of `HITTER_NAMES`."""
    if wrists is None:
        own = len(HITTER_NAMES) - len(_SHARED)
        return (
            np.full((len(times), len(GROUPS["players"])), np.nan),
            np.full((len(times), len(PLAYER_IDS), own), np.nan),
        )
    beside = wrists.beside(times, place)
    away, speed = beside.distance_ft, beside.speed_ft_s
    order = np.argsort(away, axis=1)  # NaN last
    ranked = [np.take_along_axis(values, order, axis=1) for values in (away, speed)]
    around = [_shifted(away, k) for k in _WRIST_AROUND]
    nearest = [np.fmin.reduce(values, axis=1) for values in around]
    others = np.stack(
        [np.fmin.reduce(np.delete(away, n, axis=1), axis=1) for n in range(len(PLAYER_IDS))], axis=1
    )
    own = np.stack([away, away - others, speed, *around, beside.foot_y - NET_Y], axis=2)
    return np.column_stack([*ranked, *nearest]), own


def _side(times: np.ndarray, xy: np.ndarray, offsets: range) -> _Curve:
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
