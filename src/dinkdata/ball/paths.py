"""Linking the trained tracker's heat map peaks into the ball's path (DESIGN 6.5 step 4).

A frame's strongest peak is often not the ball. A head can score 0.8 while the ball beside it
scores 0.5. So the path is chosen over the whole video at once. A path takes at most one peak a
frame, and of every possible set of paths the one with the best total wins. A peak with a higher
score adds more to its path. A path pays for its start, for each frame it skips and for each turn.
A step in which it hardly moves costs more than the peak adds, so a head loses and a ball doesn't.
Places that have a peak most of the time are left out before the search. A hit turns the ball
once. The cost of a turn grows slowly with its size, so the path goes on through a hit. This is a
dynamic program over the last two peaks of a path, because a turn needs both.

The path is then cut into flights where the ball turns sharply, at a hit or a bounce. `flights`
drops those of a ball that never crosses our net, and the search runs again without their peaks.
After each flight the ball is followed for up to 2 s as it slows down and lies still, and short
gaps are filled.

Speeds are in feet a second from frame timestamps. The heat map doesn't give the ball's width, so
the scale at a peak is that of a ball between the smallest and the largest `view` allows there.

The numbers were set on the 36 dev clips v1 was run on (#220), where F1 at 10 px is 0.799. Settings
picked without some of the cameras had 0.785 on those cameras. Leaving out what stands still costs
recall on a ball that hardly moves, such as one in a hand: 298 of 517 are found, against 991 of
1,245 that move at least 1 ft in a quarter of a second. Those numbers are from before the ball was
followed after a flight. That step was set on dev too, with the peaks of 4 later trackers.
"""

from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np

from dinkdata.ball.flights import MAX_GAP_FRAMES, Flight, fill, our_flights
from dinkdata.ball.view import BALL_FT, BallView, VideoSize
from dinkdata.contracts.ball import MAX_PEAKS, BallRow

LEAST_LINKED = 0.02
"""A peak that scores less isn't part of any path."""
PAYS_FROM = 0.08
"""A peak adds log(score / this), so one below it costs its path a little."""
START_COST = 8.0
"""What a path pays to begin. The best peak adds 2.5, so a path has at least 4 peaks."""
SKIP_COST = 0.5
"""For each frame inside a path without its peak."""
SLOW_COST = 0.25
SLOW_FT_S = 2.0
"""A step to a peak that stands still pays back all that the peak adds, and SLOW_COST more, so it
loses whatever the peak scores. At SLOW_FT_S it pays 37% of that and at twice this speed almost
nothing. A ball at the top of its arc pays for a few steps, a head for all. The speed is higher
where the error of a peak's place alone could look like motion."""
TURN_COST = 0.5
TURN_FT_S = 2.0
PLACE_ERROR = 1.5
"""A turn is a change of velocity from one step to the next. Up to `_looseness` it says little:
that is TURN_FT_S, plus what this many of the network's input pixels of error in each step come
to. A turn of that size costs 0.35, and one 10 times as large, a hard hit, 2.3."""
STILL_S = 2.0
STILL_FT = 0.75
STILL_SHARE = 0.75
"""A place is still when at least STILL_SHARE of the frames up to STILL_S before and after a peak
have a peak within STILL_FT of it. No flight has those peaks, whatever they score. SLOW_COST
can't tell when a head's peak jumps by a pixel or two of the network's input, because that looks
fast from frame to frame."""
MAX_SPEED_FT_S = 100.0
"""Faster than hard amateur drives, about 60 mph off the paddle."""
CONTACT = 3.0
"""A path is cut into two flights at a turn of more than this many times `_looseness`."""
MIN_POINTS = 3
"""The fewest peaks in a flight, enough for a curve."""

FOLLOW_S = 2.0
"""The longest a ball is followed after a flight, as it slows down and lies still."""
FOLLOW_LEAST_S = 0.5
"""What is followed for less than this isn't kept. It is mostly a hand, a paddle or a shoe that the
ball just left."""
FOLLOW_FT_S = 8.0
"""A ball that is followed moves no faster than this, or its path would have gone on."""
FOLLOW_GAP = 5
"""The most frames in a row without its peak."""
THERE_BEFORE_S = 0.3
"""What is followed isn't the ball if it was already there this long before the flight ended. It
is the head or the hand that the ball came to."""
THERE_FOR_S = 2.0
"""How far back from the end of the flight to look for it."""
THERE_SHARE = 0.5
"""A place already had something in it when at least this share of the earlier frames have a peak
within STILL_FT of it. It is less than STILL_SHARE because the ball can hide a head as it comes."""

SCORES = (0.0, 0.3, 0.5, 1.0)
SHARE_RIGHT = (0.3, 0.55, 0.97, 0.98)
"""`conf` of a linked peak by its score: the share of such rows within 10 px of the ball on the
dev clips, rounded. They fit the two trackers trained on all 67 clips, v3 and v5 (#221). v1's weak
peaks were right more often. A new version whose scores mean something else needs new numbers."""
BEST_PEAKS = (0.0, 0.05, 0.2, 0.4, 0.6)
SHARE_EMPTY = (0.95, 0.83, 0.64, 0.32, 0.05)
"""`conf` of a frame with no ball by its best peak's score: the share of such dev rows that really
had none, rounded. They were set on v1. Numbers fitted to v3 and v5 were worse on cameras left out
of the fit. A strong peak that isn't in a path is mostly our ball at rest."""

REACH = MAX_GAP_FRAMES + 1
"""How many frames ahead the next peak of a path can be."""
SLOTS = MAX_PEAKS * REACH
"""The most peaks that can come just before one."""


@dataclass(frozen=True)
class _Peaks:
    """Every peak that can be the ball, in frame order."""

    frame: np.ndarray
    t: np.ndarray
    xy: np.ndarray
    size: np.ndarray
    """The ball's width there, in pixels."""
    score: np.ndarray
    first: np.ndarray
    """The first peak of each frame, then the number of peaks."""

    def without(self, gone: np.ndarray, count: int) -> "_Peaks":
        """The other peaks of a video of `count` frames."""
        left = np.delete(np.arange(len(self.frame)), gone)
        frame = self.frame[left]
        first = np.searchsorted(frame, np.arange(count + 1))
        return _Peaks(frame, self.t[left], self.xy[left], self.size[left], self.score[left], first)


def ball_rows(
    xy: np.ndarray,
    scores: np.ndarray,
    times: np.ndarray,
    view: BallView,
    *,
    pixel: float,
    least_peak: float,
) -> tuple[list[BallRow], int, int]:
    """One row a frame, how many flights are ours and how many were dropped.

    `xy` is frames x MAX_PEAKS x 2 in video pixels and `scores` frames x MAX_PEAKS, best first.
    `pixel` is the width of one pixel of the network's input, in video pixels. A peak that scores
    less than `least_peak` isn't listed in a row's `peaks`.
    """
    usable = _usable(xy, scores, times, view)
    peaks = usable.without(_still(usable, times), len(times))
    ours, dropped = _our_ball(peaks, len(times), pixel, view)
    followed = _follow(ours, usable, times, pixel)
    chosen: list[tuple[Flight, int] | None] = [None] * len(times)
    conf = {}
    for flight in [*ours, *followed]:
        conf[id(flight)] = np.interp(flight.score, SCORES, SHARE_RIGHT)
        for i, frame in enumerate(flight.frames):
            chosen[frame] = (flight, i)
    filled = fill(chosen, conf, times, view.video_size)
    for k in _out_of_picture(chosen, view.video_size):
        filled.pop(k, None)
    rows = []
    for k, pick in enumerate(chosen):
        x = y = None
        sure = np.interp(scores[k, 0], BEST_PEAKS, SHARE_EMPTY)
        if pick is not None:
            flight, i = pick
            (x, y), sure = flight.xy[i], conf[id(flight)][i]
        elif k in filled:
            x, y, sure = filled[k]
        rows.append(
            BallRow(
                frame=k,
                t=float(times[k]),
                x=None if x is None else float(x),
                y=None if y is None else float(y),
                visible=x is not None,
                conf=float(sure),
                interpolated=pick is None and k in filled,
                peaks=[
                    (float(p[0]), float(p[1]), float(s))
                    for p, s in zip(xy[k], scores[k], strict=True)
                    if s >= least_peak
                ],
            )
        )
    return rows, len(ours), dropped


def _our_ball(
    peaks: "_Peaks", count: int, pixel: float, view: BallView
) -> tuple[list["_LinkedFlight"], int]:
    """The flights of our ball, and how many were dropped.

    A neighbour's ball in the air at the same time can have the better path. So once its flights
    are dropped, the search runs again without their peaks, until it finds only our ball.
    """
    dropped = 0
    while True:
        flights = [f for path in _paths(peaks, count, pixel) for f in _flights(peaks, path, pixel)]
        ours = our_flights(flights, view)
        kept = {id(f) for f in ours}
        others = [f.peaks for f in flights if id(f) not in kept]
        if not others:
            return ours, dropped
        dropped += len(others)
        peaks = peaks.without(np.concatenate(others), count)


def _follow(
    ours: Sequence["_LinkedFlight"], peaks: _Peaks, times: np.ndarray, pixel: float
) -> list["_LinkedFlight"]:
    """The ball after each flight, until the next one begins or FOLLOW_S has passed.

    A dead ball slows down and lies still, so the search and `_still` take it for a head. Unlike
    a head, it wasn't there before the ball came. `peaks` are all of them, with those of heads.
    """
    flying = {k: at for flight in ours for k, at in zip(flight.frames, flight.xy, strict=True)}
    gone = [
        j
        for j, k in enumerate(peaks.frame.tolist())
        if peaks.score[j] < PAYS_FROM or (k in flying and (peaks.xy[j] == flying[k]).all())
    ]
    others = peaks.without(np.array(gone, int), len(times))
    found = []
    for flight in ours:
        end = flight.frames[-1]
        until = min((k for k in flying if k > end), default=len(times))
        ahead = range(end + 1, min(until, int(np.searchsorted(times, times[end] + FOLLOW_S))))
        after = _slowly_on(others, times, end, flight.xy[-1], ahead, pixel)
        after = after[: _new_here(others, after, times, end, pixel)]
        if len(after) < MIN_POINTS or others.t[after[-1]] - times[end] < FOLLOW_LEAST_S:
            continue
        found.append(_linked(others, np.array(after)))
    return found


def _new_here(
    peaks: _Peaks, after: Sequence[int], times: np.ndarray, end: int, pixel: float
) -> int:
    """How many of the peaks `after` a flight that ended in frame `end` come before the first one
    that was already there: a head's, which has peaks from before the ball came."""
    if not after:
        return 0
    since = int(np.searchsorted(times, times[end] - THERE_FOR_S))
    start = int(peaks.frame[after[0]])
    before = _slowly_on(
        peaks, times, start, peaks.xy[after[0]], range(start - 1, since - 1, -1), pixel
    )
    if before and times[end] - peaks.t[before[-1]] >= THERE_BEFORE_S:
        return 0
    # A head can be hidden as the ball comes, so its place counts too.
    till = int(np.searchsorted(times, times[end] - THERE_BEFORE_S, side="right"))
    earlier = np.arange(peaks.first[since], peaks.first[max(till, since)])
    for n, j in enumerate(after):
        away = np.linalg.norm(peaks.xy[earlier] - peaks.xy[j], axis=1)
        near = earlier[away * BALL_FT <= STILL_FT * peaks.size[j]]
        if len(near) and len(np.unique(peaks.frame[near])) >= THERE_SHARE * (till - since):
            return n
    return len(after)


def _slowly_on(
    peaks: _Peaks, times: np.ndarray, start: int, at: np.ndarray, frames: range, pixel: float
) -> list[int]:
    """The peaks that go on through `frames` from `at` in frame `start`, forwards or backwards in
    time, at FOLLOW_FT_S or less. It is the nearest one in each frame."""
    found: list[int] = []
    last = start
    for k in frames:
        if abs(k - last) > FOLLOW_GAP + 1:
            break
        now = np.arange(peaks.first[k], peaks.first[k + 1])
        if not len(now):
            continue
        feet = np.linalg.norm(peaks.xy[now] - at, axis=1) * BALL_FT / peaks.size[now]
        wrong = PLACE_ERROR * pixel * BALL_FT / peaks.size[now]
        near = int(np.argmin(feet))
        if feet[near] <= FOLLOW_FT_S * abs(times[k] - times[last]) + wrong[near]:
            found.append(int(now[near]))
            last, at = k, peaks.xy[now[near]]
    return found


def _still(peaks: _Peaks, times: np.ndarray) -> np.ndarray:
    """The peaks that make a place still, in each frame the one nearest its middle. So our ball is
    kept where it flies past a head. Peaks below PAYS_FROM don't make a place still, because the
    network leaves faint ones in fixed places."""
    strong = peaks.score >= PAYS_FROM
    still = np.zeros(len(peaks.frame), bool)
    starts = np.searchsorted(times, times - STILL_S)
    ends = np.searchsorted(times, times + STILL_S, side="right")
    for j, k in enumerate(peaks.frame.tolist()):
        around = np.arange(int(peaks.first[starts[k]]), int(peaks.first[ends[k]]))
        around = around[strong[around]]
        away = np.linalg.norm(peaks.xy[around] - peaks.xy[j], axis=1)
        near = around[away * BALL_FT <= STILL_FT * peaks.size[j]]
        if len(np.unique(peaks.frame[near])) < STILL_SHARE * (ends[k] - starts[k]):
            continue
        middle = np.median(peaks.xy[near], axis=0)
        nearest = near[np.argsort(np.linalg.norm(peaks.xy[near] - middle, axis=1), kind="stable")]
        still[nearest[np.unique(peaks.frame[nearest], return_index=True)[1]]] = True
    return np.flatnonzero(still)


def _out_of_picture(chosen: Sequence[tuple[Flight, int] | None], size: VideoSize) -> Iterator[int]:
    """The frames of each gap in which the ball flew out over an edge of the picture and came back.
    Its last peaks are on the part that still shows, so their curve stays inside."""
    seen = [(k, pick) for k, pick in enumerate(chosen) if pick is not None]
    for (left, (a, i)), (right, (b, j)) in zip(seen, seen[1:], strict=False):
        if right - left == 1:
            continue
        before, after = _room(a.xy[i], size), _room(b.xy[j], size)
        out = before < _room(a.xy[max(0, i - 2)], size)
        back = after < _room(b.xy[min(j + 2, len(b.xy) - 1)], size)
        if (out & back & (before < a.size[i]) & (after < b.size[j])).any():
            yield from range(left + 1, right)


def _room(xy: np.ndarray, size: VideoSize) -> np.ndarray:
    """How far (x, y) is from the left, top, right and bottom edges, in pixels."""
    return np.concatenate([xy, np.array(size) - xy])


def _usable(xy: np.ndarray, scores: np.ndarray, times: np.ndarray, view: BallView) -> _Peaks:
    smallest, largest = view.sizes(xy.reshape(-1, 2))
    size = np.sqrt(smallest * largest).reshape(scores.shape)
    frame, rank = np.nonzero((scores >= LEAST_LINKED) & np.isfinite(size))
    first = np.searchsorted(frame, np.arange(len(times) + 1))
    return _Peaks(
        frame, times[frame], xy[frame, rank], size[frame, rank], scores[frame, rank], first
    )


def _paths(peaks: _Peaks, count: int, pixel: float) -> list[np.ndarray]:
    """The set of paths with the best total, none sharing a frame. Each is a row of peaks.

    `total[j, s]` is the best path that ends at peak j and came from the peak in slot s, counted
    from the first peak within REACH frames before j. The last slot is a path that starts at j.
    """
    gain = np.log(peaks.score / PAYS_FROM)
    came_from = np.zeros((len(gain), SLOTS + 1), np.int8)
    best = np.zeros(count + 1)
    """The best total of the frames before each frame."""
    ends: list[tuple[int, int] | None] = [None] * (count + 1)
    """The peak and slot that end a path in the frame before, when `best` uses it."""
    totals: deque[np.ndarray] = deque([np.zeros((0, SLOTS + 1))], maxlen=REACH)
    velocities: deque[np.ndarray] = deque([np.zeros((0, SLOTS + 1, 2))], maxlen=REACH)
    errors: deque[np.ndarray] = deque([np.zeros((0, SLOTS + 1))], maxlen=REACH)
    """How wrong each velocity can be."""
    for k in range(count):
        now = np.arange(peaks.first[k], peaks.first[k + 1])
        old = np.arange(peaks.first[max(0, k - REACH)], peaks.first[k])
        total = np.full((len(now), SLOTS + 1), -np.inf)
        velocity = np.full((len(now), SLOTS + 1, 2), np.nan)
        wrong = np.zeros((len(now), SLOTS + 1))
        total[:, SLOTS] = best[k] - START_COST
        if len(now) and len(old):
            step = _velocity(peaks, old[None, :], now[:, None])
            speed = np.linalg.norm(step, axis=-1)
            turn = np.linalg.norm(step[:, :, None] - np.concatenate(velocities), axis=-1)
            error = _step_error(peaks, old[None, :], now[:, None], pixel)
            loose = _looseness(error[:, :, None], np.concatenate(errors))
            # A path's first step turns from nothing, so it has no turn to pay for.
            turned = np.nan_to_num(TURN_COST * np.log1p((turn / loose) ** 2))
            through = np.concatenate(totals) - turned
            slot = through.argmax(axis=-1)
            stands = np.exp(-(speed**2) / (SLOW_FT_S**2 + error**2))
            cost = (SLOW_COST + np.maximum(gain[now, None], 0)) * stands
            cost += SKIP_COST * (k - peaks.frame[old] - 1)
            cost[speed > MAX_SPEED_FT_S] = np.inf
            total[:, : len(old)] = through.max(axis=-1) - cost
            velocity[:, : len(old)] = step
            wrong[:, : len(old)] = error
            came_from[now, : len(old)] = slot
        total += gain[now, None]
        totals.append(total)
        velocities.append(velocity)
        errors.append(wrong)
        best[k + 1] = best[k]
        if len(now) and total.max() > best[k]:
            best[k + 1] = total.max()
            row, slot = divmod(int(total.argmax()), SLOTS + 1)
            ends[k + 1] = (int(now[row]), slot)
    return _walk_back(peaks, ends, came_from)


def _walk_back(
    peaks: _Peaks, ends: Sequence[tuple[int, int] | None], came_from: np.ndarray
) -> list[np.ndarray]:
    paths = []
    k = len(ends) - 1
    while k > 0:
        end = ends[k]
        if end is None:
            k -= 1
            continue
        peak, slot = end
        path = [peak]
        while slot != SLOTS:
            before = int(peaks.first[max(0, peaks.frame[peak] - REACH)]) + slot
            peak, slot = before, int(came_from[peak, slot])
            path.append(peak)
        paths.append(np.array(path[::-1]))
        k = int(peaks.frame[peak])
    return paths[::-1]


def _velocity(peaks: _Peaks, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Feet a second from peaks `a` to the later peaks `b`, across and down the picture."""
    pixels = (peaks.xy[b] - peaks.xy[a]) / (peaks.t[b] - peaks.t[a])[..., None]
    return pixels * BALL_FT / peaks.size[b][..., None]


def _step_error(peaks: _Peaks, a: np.ndarray, b: np.ndarray, pixel: float) -> np.ndarray:
    """How wrong `_velocity` can be, because a heat map places a peak only so well."""
    return PLACE_ERROR * pixel * BALL_FT / peaks.size[b] / (peaks.t[b] - peaks.t[a])


def _looseness(error: np.ndarray, next_error: np.ndarray) -> np.ndarray:
    """The turn between two steps that says nothing, in feet a second."""
    return np.sqrt(TURN_FT_S**2 + error**2 + next_error**2)


@dataclass
class _LinkedFlight(Flight):
    score: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """The heat map's score at each point."""
    peaks: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    """Which peak each point is."""


def _flights(peaks: _Peaks, path: np.ndarray, pixel: float) -> list[_LinkedFlight]:
    """The path, cut where its velocity jumps. A jump beside skipped frames happened in them."""
    steps = _velocity(peaks, path[:-1], path[1:])
    turns = np.linalg.norm(np.diff(steps, axis=0), axis=1)
    error = _step_error(peaks, path[:-1], path[1:], pixel)
    turns = turns / _looseness(error[:-1], error[1:])
    skips = np.diff(peaks.frame[path]) > 1
    cuts = [0]
    for turn in np.flatnonzero(turns > CONTACT):
        i = turn + 1 if skips[turn] and not skips[turn + 1] else turn + 2
        if i - cuts[-1] >= MIN_POINTS and len(path) - i >= MIN_POINTS:
            cuts.append(int(i))
    return [_linked(peaks, part) for part in np.split(path, cuts[1:])]


def _linked(peaks: _Peaks, part: np.ndarray) -> _LinkedFlight:
    return _LinkedFlight(
        frames=[int(f) for f in peaks.frame[part]],
        t=[float(t) for t in peaks.t[part]],
        xy=list(peaks.xy[part]),
        size=[float(s) for s in peaks.size[part]],
        score=peaks.score[part],
        peaks=part,
    )
