"""Linking blobs into smooth flights, one tracklet for each, and choosing the ball's.

A ball between two contacts follows a smooth curve: gravity and drag pull on it, and nothing
else does. So a tracklet grows by the blob nearest to where the curve through its last points
leads, and it ends at a hit or a bounce, where the curve breaks, or at a player, where the
blob's size jumps. The next flight is a new tracklet. A slow tracklet that doesn't fall the way
a ball does is dropped.

Lengths are in ball widths and speeds in feet a second, through the ball's width at that place
in the picture, so nothing depends on the video's size. Times are frame timestamps. The ball's
depth isn't known, so a speed is what it would be at the blob's own size, and the limits are
wide.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from dinkdata.ball.blobs import Blobs
from dinkdata.ball.view import BALL_FT, BallView

MAX_SPEED_FT_S = 100.0
"""Faster than hard amateur drives, about 60 mph off the paddle."""
MIN_SPEED_FT_S = 2.0
"""A tracklet whose average speed is under this is a person, a paddle at rest or a rolling
ball. It is low because a ball that comes straight at the camera hardly moves in the picture."""
MIN_TRAVEL = 2.0
"""Ball widths a tracklet must cover from end to end of its box."""
MIN_FALL_FT_S2 = 8.0
"""A flight no faster than a person must bend down the picture at least this fast, where free
fall is 32 ft/s2. The rest is allowed for a ball whose size or depth changes. People, arms and
paddles don't fall."""
FALL_NOISE = 0.25
"""Ball widths a blob's centre may be off, at least. A flight that is too short to show a fall
through this is kept."""
MAX_PERSON_FT_S = 15.0
"""A fast run. A faster flight isn't a person, so it needn't bend down: a smash that flies away
from a low camera bends up the picture."""
GATE = 1.0
"""Ball widths a blob may lie from the predicted point, plus GATE_SPEED of the predicted step,
because a fast ball's streak has a less certain centre."""
GATE_SPEED = 0.15
SIZE_CHANGE = 2.0
"""How many times wider or narrower a blob may be than the flight's last points. A ball that
reaches a player joins a larger blob, and the flight ends there."""
MAX_MISS_S = 0.12
"""A tracklet ends when no blob has fitted it for this long."""
MIN_POINTS = 4
CURVE_POINTS = 6
"""The last points of a flight that its next place and its width are taken from."""
CHAIN_GAP_S = 0.5
"""Two tracklets can be the same ball when one starts within this time of the other's end."""
CHAIN_SPEED = 1.25
"""How much faster than its flights a ball can cross the gap between them. Nearer the camera
the same speed covers more pixels."""
CHAIN_REACH = 3.0
"""Extra ball widths allowed between such tracklets."""
FULL_CONTRAST = 40.0
"""Grey levels of contrast that count as a clear ball."""
LENGTH_SCALE = 6.0
"""A tracklet of this many points has 63% of the confidence of a very long one."""


@dataclass
class Tracklet:
    """One smooth flight. `frames` are places in the blob list, which are frame indexes."""

    frames: list[int] = field(default_factory=list)
    t: list[float] = field(default_factory=list)
    blobs: list[int] = field(default_factory=list)
    """Which blob of each frame."""
    xy: list[np.ndarray] = field(default_factory=list)
    size: list[float] = field(default_factory=list)
    contrast: list[float] = field(default_factory=list)
    misfit: list[float] = field(default_factory=list)
    """How far each added blob was from its predicted place, in ball widths."""

    def predict(self, t: float) -> np.ndarray:
        return curve_at(self.t[-CURVE_POINTS:], self.xy[-CURVE_POINTS:], t)

    def add(self, frame: int, t: float, blob: int, blobs: Blobs) -> "Tracklet":
        self.frames.append(frame)
        self.t.append(t)
        self.blobs.append(blob)
        self.xy.append(blobs.xy[blob])
        self.size.append(float(blobs.size[blob]))
        self.contrast.append(float(blobs.contrast[blob]))
        return self

    def is_flight(self) -> bool:
        """Long enough, far enough and fast enough to be a ball in play, and falling like one
        unless it is too fast to be a person."""
        if len(self.frames) < MIN_POINTS:
            return False
        points, size = np.array(self.xy), float(np.median(self.size))
        path = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        speed = path / size * BALL_FT / (self.t[-1] - self.t[0])
        travel = float(np.linalg.norm(np.ptp(points, axis=0)))
        far_and_fast = travel >= MIN_TRAVEL * size and speed >= MIN_SPEED_FT_S
        return far_and_fast and (speed > MAX_PERSON_FT_S or self._can_fall(points[:, 1] / size))

    def _can_fall(self, down: np.ndarray) -> bool:
        """Whether gravity can be acting, from how far down the picture each point is, in ball
        widths. The fitted fall plus 2 standard errors must reach MIN_FALL_FT_S2, so a short
        flight always passes. A flight with a soft bounce inside it bends up as a whole, so it
        also passes when a curve with a kick upward fits it and falls on both sides."""
        t = np.array(self.t) - self.t[0]
        curve = np.vander(t, 3)
        fall, error = _fall(curve, down)
        if fall + 2 * error >= MIN_FALL_FT_S2:
            return True
        for bounce in t[2:-2]:
            kicked = np.column_stack([curve, np.maximum(t - bounce, 0)])
            if _fall(kicked, down)[0] >= MIN_FALL_FT_S2:
                return True
        return False

    def confidence(self) -> np.ndarray:
        """One value from 0 to 1 for each point: how well the curve fits, how long the flight
        is, and how clear the blob is."""
        fit = np.exp(-(float(np.mean(self.misfit)) ** 2))
        length = 1 - np.exp(-len(self.frames) / LENGTH_SCALE)
        return fit * length * np.minimum(1.0, np.array(self.contrast) / FULL_CONTRAST)


def _fall(powers: np.ndarray, down: np.ndarray) -> tuple[float, float]:
    """The downward acceleration of a fit whose first column is time squared, and its standard
    error, in ft/s2."""
    weights, *_ = np.linalg.lstsq(powers, down, rcond=None)
    free = max(len(down) - powers.shape[1], 1)
    misfit = np.sqrt(np.sum((powers @ weights - down) ** 2) / free)
    error = max(float(misfit), FALL_NOISE) * np.sqrt(np.linalg.pinv(powers.T @ powers)[0, 0])
    return 2 * BALL_FT * float(weights[0]), 2 * BALL_FT * float(error)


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


def link(frames: Sequence[Blobs], times: np.ndarray) -> list[Tracklet]:
    """Every flight in the video, some of them overlapping."""
    done: list[Tracklet] = []
    active: list[Tracklet] = []
    for k, blobs in enumerate(frames):
        t = float(times[k])
        taken = {b for track in active if (b := _extend(track, k, t, blobs)) is not None}
        still = [a for a in active if t - a.t[-1] <= MAX_MISS_S]
        done += [a for a in active if t - a.t[-1] > MAX_MISS_S]
        active = _distinct(still)
        if k and len(blobs):
            active += _seeds(k, times, frames, taken)
    return [a for a in [*done, *active] if a.is_flight()]


def _extend(track: Tracklet, k: int, t: float, blobs: Blobs) -> int | None:
    """Add the blob nearest the track's prediction, if one is close enough. Returns the blob
    when the track is long enough to own it."""
    if not len(blobs):
        return None
    ahead = track.predict(t)
    off = np.linalg.norm(blobs.xy - ahead, axis=1)
    step = float(np.linalg.norm(ahead - track.xy[-1]))
    width = float(np.median(track.size[-CURVE_POINTS:]))
    off[np.maximum(blobs.size / width, width / blobs.size) > SIZE_CHANGE] = np.inf
    best = int(np.argmin(off))
    if off[best] > GATE * track.size[-1] + GATE_SPEED * step:
        return None
    track.misfit.append(float(off[best]) / track.size[-1])
    track.add(k, t, best, blobs)
    return best if len(track.frames) >= MIN_POINTS else None


def _distinct(tracks: list[Tracklet]) -> list[Tracklet]:
    """Tracks that came to share their last 2 blobs are one flight. Keep the longest."""
    best: dict[tuple[int, ...], Tracklet] = {}
    for track in sorted(tracks, key=lambda a: -len(a.frames)):
        best.setdefault((*track.frames[-2:], *track.blobs[-2:]), track)
    return list(best.values())


def _seeds(k: int, times: np.ndarray, frames: Sequence[Blobs], taken: set[int]) -> list[Tracklet]:
    """A 2-point track from each blob of the frame before to each blob no flight owns."""
    before, now = frames[k - 1], frames[k]
    start, end = float(times[k - 1]), float(times[k])
    if not len(before) or end - start > MAX_MISS_S:
        return []
    seeds = []
    for b in range(len(now)):
        if b in taken:
            continue
        reach = _reach(float(now.size[b]), end - start)
        for a in np.flatnonzero(np.linalg.norm(before.xy - now.xy[b], axis=1) <= reach):
            track = Tracklet()
            seeds.append(track.add(k - 1, start, int(a), before).add(k, end, b, now))
    return seeds


def _reach(size: float, seconds: float) -> float:
    """The farthest a ball of this width can go, in pixels."""
    return MAX_SPEED_FT_S * seconds / BALL_FT * size


def our_tracklets(tracks: Sequence[Tracklet], view: BallView) -> list[Tracklet]:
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


def follows(a: Tracklet, b: Tracklet) -> bool:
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


def choose(tracks: Sequence[Tracklet], count: int) -> list[tuple[Tracklet, int] | None]:
    """The tracklet and the place in it that give each frame's ball. The flight with the most
    total confidence takes its frames first, and the others get what is left."""
    chosen: list[tuple[Tracklet, int] | None] = [None] * count
    for track in sorted(tracks, key=lambda a: -float(a.confidence().sum())):
        free = [i for i, f in enumerate(track.frames) if chosen[f] is None]
        if len(free) >= MIN_POINTS:
            for i in free:
                chosen[track.frames[i]] = (track, i)
    return chosen
