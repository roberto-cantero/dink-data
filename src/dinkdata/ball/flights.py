"""Flights: the smooth pieces of a ball's path, and what is true of them for any tracker.

A ball between two contacts follows a smooth curve, and a flight is the points on it. Both
trackers cut their points into flights, each in its own way, and share the rest: which flights
can be one ball, which are a neighbour's, and how a short gap is filled.

Lengths are in ball widths and times are frame timestamps, so they don't depend on the video's
size or its frame rate. Only the longest gap to fill is a number of frames.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TypeVar

import numpy as np

from dinkdata.ball.view import BallView, VideoSize

CURVE_POINTS = 6
"""The last points of a flight that its next place is taken from."""
CHAIN_GAP_S = 0.5
"""Two flights can be the same ball when one starts within this time of the other's end."""
CHAIN_SPEED = 1.25
"""How much faster than its flights a ball can cross the gap between them. Nearer the camera
the same speed covers more pixels."""
CHAIN_REACH = 3.0
"""Extra ball widths allowed between such flights."""
MAX_GAP_FRAMES = 10
"""The longest gap that is filled (DESIGN 6.5 step 4)."""
MEET = 3.0
"""Two flights meet at a hit or a bounce when their curves come this close, in ball widths."""

Filled = tuple[float, float, float]
"""x, y and conf of a filled frame."""


@dataclass
class Flight:
    """One smooth flight. `frames` are frame indexes."""

    frames: list[int] = field(default_factory=list)
    t: list[float] = field(default_factory=list)
    xy: list[np.ndarray] = field(default_factory=list)
    size: list[float] = field(default_factory=list)
    """The ball's width at each point, in pixels."""


F = TypeVar("F", bound=Flight)


def curve_at(t: Sequence[float], xy: Sequence[np.ndarray], at: float | np.ndarray) -> np.ndarray:
    """The curve through the points, at time `at`: a constant-acceleration fit, or a constant
    velocity through 2 points. Gives (2,) for one time and (N, 2) for N."""
    times = np.asarray(t) - t[-1]
    degree = min(2, len(times) - 1)
    powers = np.vander(times, degree + 1)
    weights, *_ = np.linalg.lstsq(powers, np.asarray(xy), rcond=None)
    return (
        np.vander(np.atleast_1d(at) - t[-1], degree + 1).dot(weights).reshape(np.shape(at) + (2,))
    )


def our_flights(tracks: Sequence[F], view: BallView) -> list[F]:
    """Drop the flights of a ball that never crosses our net, such as a neighbour's.

    Flights that can be one ball are grouped, and a group stays when any of it is seen over our
    net. Without a calibration every flight stays. The picture doesn't give the ball's depth, so
    a ball on a court behind ours also looks like it is over our net, and it stays too.
    """
    order = sorted(tracks, key=lambda a: a.t[0])
    group = list(range(len(order)))

    def root(i: int) -> int:
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for i, a in enumerate(order):
        for j in range(i + 1, len(order)):
            if order[j].t[0] > a.t[-1] + CHAIN_GAP_S:
                break
            if follows(a, order[j]):
                group[root(j)] = root(i)
    over = {root(i) for i, a in enumerate(order) if view.over_net(np.array(a.xy))}
    return [a for i, a in enumerate(order) if root(i) in over]


def follows(a: Flight, b: Flight) -> bool:
    """Whether the ball of `a` could have reached the start of `b` in time, no faster than it
    flew before or after."""
    wait = b.t[0] - a.t[-1]
    if not 0 <= wait <= CHAIN_GAP_S:
        return False
    speed = max(_speed(a.t[-2:], a.xy[-2:]), _speed(b.t[:2], b.xy[:2]))
    reach = CHAIN_SPEED * speed * wait + CHAIN_REACH * max(a.size[-1], b.size[0])
    return bool(np.linalg.norm(b.xy[0] - a.xy[-1]) <= reach)


def _speed(t: Sequence[float], xy: Sequence[np.ndarray]) -> float:
    """Pixels a second between two points."""
    return float(np.linalg.norm(xy[1] - xy[0])) / (t[1] - t[0])


def fill(
    chosen: Sequence[tuple[Flight, int] | None],
    conf: dict[int, np.ndarray],
    times: np.ndarray,
    size: VideoSize,
) -> dict[int, Filled]:
    """A position for each frame of every short gap whose two sides are one ball. A ball whose
    curve leaves the picture, such as a lob, stays not visible there."""
    filled: dict[int, Filled] = {}
    seen = [k for k, pick in enumerate(chosen) if pick is not None]
    for left, right in zip(seen, seen[1:], strict=False):
        before, after = chosen[left], chosen[right]
        if not 1 < right - left <= MAX_GAP_FRAMES + 1 or before is None or after is None:
            continue
        gap = np.arange(left + 1, right)
        curve = _bridge(before, after, times[gap])
        if curve is not None:
            sure = min(conf[id(a)][i] for a, i in (before, after)) / 2
            inside = ((curve >= 0) & (curve <= size)).all(axis=1)
            places = zip(gap[inside], curve[inside], strict=True)
            filled.update((int(k), (x, y, sure)) for k, (x, y) in places)
    return filled


def _bridge(
    before: tuple[Flight, int], after: tuple[Flight, int], at: np.ndarray
) -> np.ndarray | None:
    """The ball's place at each time of a gap, or None when its sides can't be one ball.

    Inside one flight it is the curve through the points on both sides. Between two flights it
    follows the first one's curve until the curves are closest, then the second one's.
    """
    (a, i), (b, j) = before, after
    head = slice(max(0, i + 1 - CURVE_POINTS), i + 1)
    tail = slice(j, j + CURVE_POINTS)
    if a is b:
        near = slice(max(0, i + 1 - CURVE_POINTS // 2), j + CURVE_POINTS // 2)
        return curve_at(a.t[near], a.xy[near], at)
    if not follows(a, b):
        return None
    ends = np.array([a.t[i], *at, b.t[j]])
    first, second = curve_at(a.t[head], a.xy[head], ends), curve_at(b.t[tail], b.xy[tail], ends)
    apart = np.linalg.norm(first - second, axis=1)
    meet = int(np.argmin(apart))
    if apart[meet] > MEET * max(a.size[i], b.size[j]):
        return None
    return np.where((np.arange(len(ends)) <= meet)[:, None], first, second)[1:-1]
