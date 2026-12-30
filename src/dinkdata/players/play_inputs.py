"""What the rally model reads of each moment of a recording (#340). Owner: Marti.

The model judges every `STEP_S` whether a rally is on, from what happens in windows of a few
seconds before and after that moment. It reads three things:

- The ball: how often it is seen, how fast and how widely it moves in the picture, its trips from
  behind a baseline over the net (`flights.find_flights`), and how often it changes sides. Trips and
  sides come from sight lines, never from a court position of the ball (docs/COURT.md).
- The players: how many are seen in each half, how far the front and the back one stand from the
  net, and how fast they move. They are told apart by place, never by name.
- The hits, from the event spotter: the hit probability, the number of hits, the time between them
  and how often they change sides. Another stage gives them as `HitsSeen`.

It never reads the serve line-up, the camera setup or a name.

What can't be known is NaN, which the trees read as "missing". That is so for the places of a half
where nobody is seen, the movement of a ball that isn't, and every hit input without hits. A
missing player is common, because low cameras cut off the near side, so the count still says 0. That
includes a sampled frame that shows nobody at all.

Times are the frame timestamps. A window is cut by time and holds whatever frames the recording has
there, so dropped frames don't look like a lost ball. Movement in the picture is in picture heights
and movement on the court in feet.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.court.zones import Half
from dinkdata.players.extract import STEP_S as SAMPLE_S
from dinkdata.players.extract import sample_frames
from dinkdata.players.flights import FLIGHT_S, find_flights, net_sides
from dinkdata.players.formation import from_net
from dinkdata.players.serve_check import halves
from dinkdata.players.serve_time import BallSeen

STEP_S = 0.1
"""Seconds between the moments judged."""
BALL_GAP_S = 0.2
"""Two sightings farther apart than this say nothing about the ball's speed."""
RUN_S = 0.5
"""A player's speed is read over up to this long, because a far foot point jumps from one sampled
frame to the next."""
MIN_RUN_S = 0.25
"""A track seen for less than this has no speed yet."""

_HALVES: tuple[Half, Half] = ("near", "far")
_WINDOWED = (
    "ball_seen",
    "ball_speed",
    "ball_spread",
    "trips",
    "sides",
    *(f"{h}_{name}" for h in _HALVES for name in ("seen", "front_ft", "back_ft", "speed_ft_s")),
    "hit_p",
    "hits",
    "hit_sides",
)
_NEAREST = ("since_trip_s", "to_next_trip_s", "since_hit_s", "to_next_hit_s", "between_hits_s")


@dataclass(frozen=True)
class HitsSeen:
    """What the event spotter says about a whole recording."""

    t: np.ndarray
    """Every judged frame's t, in order."""
    p: np.ndarray
    """The probability of a hit at each of them. NaN where the spotter couldn't judge."""
    hit_t: np.ndarray
    """The times of the sure hits, in order."""
    hit_half: tuple[Half | None, ...]
    """The half each sure hit came from. None when unknown."""


@dataclass(frozen=True)
class PlayInputs:
    t: np.ndarray
    """(N,): the moments, `STEP_S` apart, from the first frame on."""
    names: tuple[str, ...]
    values: np.ndarray
    """(N, len(names))."""


def input_names(windows: Sequence[float]) -> tuple[str, ...]:
    """The inputs' names for these windows, in seconds."""
    windowed = (f"{name}_{side}_{w:g}s" for name in _WINDOWED for w in windows for side in _SIDES)
    return (*windowed, *_NEAREST)


_SIDES = ("before", "after")


def play_inputs(
    ball: BallSeen,
    camera: CameraCalibration,
    table: pa.Table,
    hits: HitsSeen | None = None,
    *,
    windows: Sequence[float],
) -> PlayInputs:
    """The inputs of every moment, from a recording's ball, its players.parquet and, when there is a
    spotter, its hits. Trips and hits farther away than the longest window are missing."""
    moments = np.arange(ball.clock_t[0], ball.clock_t[-1] + 1e-9, STEP_S)
    spans = [span for w in windows for span in ((moments - w, moments), (moments, moments + w))]
    reach = max(windows)
    trips = np.array([f.start_t for f in find_flights(ball, camera)])
    columns = [
        *_ball(ball, camera.image_size.height, spans),
        *_counts(trips, spans),
        *_counts(_side_changes(ball, camera), spans),
        *_players(table, ball.clock_t, spans),
        *_hits(hits, spans),
        *_nearest(trips, moments, reach),
    ]
    if hits is None:
        columns += [np.full(len(moments), np.nan)] * 3
    else:
        since, until = _nearest(hits.hit_t, moments, reach)
        columns += [since, until, since + until]
    return PlayInputs(moments, input_names(windows), np.column_stack(columns))


_Span = tuple[np.ndarray, np.ndarray]
"""Each moment's window: it holds what comes after the first time, up to the second."""


def _rows(t: np.ndarray, span: _Span) -> tuple[np.ndarray, np.ndarray]:
    """The rows of the sorted times `t` in each window, as first and past-the-last."""
    first, last = (np.searchsorted(t, edge + 1e-9, side="right") for edge in span)
    return first, last


def _counts(t: np.ndarray, spans: Sequence[_Span]) -> list[np.ndarray]:
    """How many of the sorted times are in each window."""
    counted = []
    for span in spans:
        first, last = _rows(t, span)
        counted.append((last - first).astype(float))
    return counted


def _total(t: np.ndarray, values: np.ndarray, span: _Span) -> np.ndarray:
    """The sum of the values in each window."""
    first, last = _rows(t, span)
    up_to = np.concatenate([[0.0], np.cumsum(values)])
    return up_to[last] - up_to[first]


def _mean(t: np.ndarray, values: np.ndarray, span: _Span) -> np.ndarray:
    """The mean of the known values in each window. NaN without any."""
    known = np.isfinite(values)
    count = _total(t, known.astype(float), span)
    total = _total(t, np.where(known, values, 0.0), span)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _ball(ball: BallSeen, height: int, spans: Sequence[_Span]) -> list[np.ndarray]:
    seen = np.isin(ball.clock_frame, ball.frame).astype(float)
    x, y = ball.x / height, ball.y / height
    dt = np.diff(ball.t, prepend=-np.inf)
    near = dt <= BALL_GAP_S
    step = np.hypot(np.diff(x, prepend=0.0), np.diff(y, prepend=0.0))
    share, speed, spread = [], [], []
    for span in spans:
        share.append(_mean(ball.clock_t, seen, span))
        seconds = _total(ball.t, np.where(near, dt, 0.0), span)
        path = _total(ball.t, np.where(near, step, 0.0), span)
        speed.append(np.where(seconds > 1e-6, path / np.maximum(seconds, 1e-6), np.nan))
        varies = sum(_mean(ball.t, v**2, span) - _mean(ball.t, v, span) ** 2 for v in (x, y))
        spread.append(np.sqrt(np.maximum(varies, 0.0)))
    return [*share, *speed, *spread]


def _side_changes(ball: BallSeen, camera: CameraCalibration) -> np.ndarray:
    """When the ball is first seen on the other side of the net than just before. A ball that was
    lost for longer than a flight takes may have been carried over."""
    if not len(ball.t):
        return ball.t
    near, far = net_sides(ball, camera)
    known = near | far
    t, side = ball.t[known], far[known]
    return t[1:][(side[1:] != side[:-1]) & (np.diff(t) <= FLIGHT_S)]


def _players(table: pa.Table, clock_t: np.ndarray, spans: Sequence[_Span]) -> list[np.ndarray]:
    times, seen = _by_frame(table)
    empty = _empty_frames(times, clock_t)
    nobody = np.full((len(empty), seen.shape[1]), np.nan)
    nobody[:, [4 * k for k in range(len(_HALVES))]] = 0
    order = np.argsort(np.concatenate([times, empty]), kind="stable")
    times = np.concatenate([times, empty])[order]
    seen = np.concatenate([seen, nobody])[order]
    return [_mean(times, seen[:, k], span) for k in range(seen.shape[1]) for span in spans]


def _empty_frames(seen_t: np.ndarray, clock_t: np.ndarray) -> np.ndarray:
    """The times of the sampled frames that show nobody. players.parquet has no row for them, so
    they are the frames the players stage samples with no seen frame within half a step."""
    sampled = clock_t[sample_frames(clock_t, clock_t[0], clock_t[-1] + 1.0)]
    padded = np.concatenate([[-np.inf], seen_t, [np.inf]])
    after = np.searchsorted(padded, sampled)
    away = np.minimum(sampled - padded[after - 1], padded[after] - sampled)
    return sampled[away > SAMPLE_S / 2]


def _by_frame(table: pa.Table) -> tuple[np.ndarray, np.ndarray]:
    """The t of each sampled frame that shows somebody, and for the near and then the far half: the
    number of players seen, the front and the back one's distance from the net and their mean
    speed."""
    frame, t = table.column("frame").to_numpy(), table.column("t").to_numpy()
    feet = table.column("foot_court").to_pylist()
    speed = _speeds(t, table.column("track_id").to_numpy(), feet)
    starts = np.flatnonzero(np.diff(frame, prepend=-1))
    ends = np.append(starts[1:], len(frame))[: len(starts)]
    out = np.full((len(starts), 8), np.nan)
    for n, (first, last) in enumerate(zip(starts, ends, strict=True)):
        rows = [i for i in range(first, last) if feet[i] is not None]
        by_half = halves([tuple(feet[i]) for i in rows])
        for k, half in enumerate(_HALVES):
            mine = [rows[i] for i in by_half[half]]
            out[n, 4 * k] = len(mine)
            if mine:
                away = [from_net(feet[i]) for i in mine]
                out[n, 4 * k + 1 : 4 * k + 3] = min(away), max(away)
                moving = [speed[i] for i in mine if np.isfinite(speed[i])]
                if moving:
                    out[n, 4 * k + 3] = np.mean(moving)
    return t[starts], out


def _speeds(t: np.ndarray, track: np.ndarray, feet: Sequence) -> np.ndarray:
    """Each row's speed in feet a second, from where its track was up to `RUN_S` before."""
    speed = np.full(len(t), np.nan)
    placed = np.array([i for i in range(len(t)) if feet[i] is not None], dtype=int)
    if not len(placed):
        return speed
    at = np.array([feet[i] for i in placed], dtype=float)
    for one in np.unique(track[placed]):
        mine = np.flatnonzero(track[placed] == one)
        when = t[placed[mine]]
        before = np.searchsorted(when, when - RUN_S - 1e-9)
        dt = when - when[before]
        moved = np.linalg.norm(at[mine] - at[mine[before]], axis=1)
        ran = dt >= MIN_RUN_S
        speed[placed[mine[ran]]] = moved[ran] / dt[ran]
    return speed


def _hits(hits: HitsSeen | None, spans: Sequence[_Span]) -> list[np.ndarray]:
    if hits is None:
        return [np.full(len(spans[0][0]), np.nan)] * (3 * len(spans))
    sided = [(t, h) for t, h in zip(hits.hit_t, hits.hit_half, strict=True) if h is not None]
    changes = [t for (_, a), (t, b) in zip(sided, sided[1:], strict=False) if a != b]
    return [
        *(_mean(hits.t, hits.p, span) for span in spans),
        *_counts(hits.hit_t, spans),
        *_counts(np.array(changes, dtype=float), spans),
    ]


def _nearest(t: np.ndarray, moments: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """The seconds since the last of the sorted times and until the next, NaN beyond `reach`."""
    padded = np.concatenate([[-np.inf], t, [np.inf]])
    after = np.searchsorted(padded, moments + 1e-9, side="right")
    since, until = moments - padded[after - 1], padded[after] - moments
    return np.where(since <= reach, since, np.nan), np.where(until <= reach, until, np.nan)
