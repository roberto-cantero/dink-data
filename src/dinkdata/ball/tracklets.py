"""Linking blobs into smooth flights, one tracklet for each, and choosing the ball's.

A ball between two contacts follows a smooth curve: gravity and drag pull on it, and nothing
else does. So a tracklet grows by the blob nearest to where the curve through its last points
leads, and it ends at a hit or a bounce, where the curve breaks. The next flight is a new
tracklet. A tracklet too short, too slow or too still to be a ball in play is dropped.

Lengths are in ball widths and speeds in feet a second, through the ball's width at that place
in the picture, so nothing depends on the video's size. Times are frame timestamps. The ball's
depth isn't known, so a speed is what it would be at the blob's own size, and the limits are
wide.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from dinkdata.ball.blobs import Blobs
from dinkdata.ball.flights import CURVE_POINTS, Flight, curve_at
from dinkdata.ball.view import BALL_FT

MAX_SPEED_FT_S = 100.0
"""Faster than hard amateur drives, about 60 mph off the paddle."""
MIN_SPEED_FT_S = 4.0
"""A tracklet whose average speed is under this is a person, a paddle at rest or a rolling
ball. It is low because a ball that comes straight at the camera hardly moves in the picture."""
MIN_TRAVEL = 4.0
"""Ball widths a tracklet must cover from end to end of its box."""
GATE = 1.0
"""Ball widths a blob may lie from the predicted point, plus GATE_SPEED of the predicted step,
because a fast ball's streak has a less certain centre."""
GATE_SPEED = 0.15
MAX_MISS_S = 0.12
"""A tracklet ends when no blob has fitted it for this long."""
MIN_POINTS = 4
FULL_CONTRAST = 40.0
"""Grey levels of contrast that count as a clear ball."""
LENGTH_SCALE = 6.0
"""A tracklet of this many points has 63% of the confidence of a very long one."""


@dataclass
class Tracklet(Flight):
    """One smooth flight of blobs."""

    blobs: list[int] = field(default_factory=list)
    """Which blob of each frame."""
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
        """Long enough, far enough and fast enough to be a ball in play."""
        if len(self.frames) < MIN_POINTS:
            return False
        points, size = np.array(self.xy), float(np.median(self.size))
        path = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        speed = path / size * BALL_FT / (self.t[-1] - self.t[0])
        travel = float(np.linalg.norm(np.ptp(points, axis=0)))
        return travel >= MIN_TRAVEL * size and speed >= MIN_SPEED_FT_S

    def confidence(self) -> np.ndarray:
        """One value from 0 to 1 for each point: how well the curve fits, how long the flight
        is, and how clear the blob is."""
        fit = np.exp(-(float(np.mean(self.misfit)) ** 2))
        length = 1 - np.exp(-len(self.frames) / LENGTH_SCALE)
        return fit * length * np.minimum(1.0, np.array(self.contrast) / FULL_CONTRAST)


def link(frames: Sequence[Blobs], times: np.ndarray) -> list[Tracklet]:
    """Every flight in the video, some of them overlapping."""
    done: list[Tracklet] = []
    active: list[Tracklet] = []
    for k, blobs in enumerate(frames):
        t = float(times[k])
        done += [a for a in active if t - a.t[-1] > MAX_MISS_S]
        still = [a for a in active if t - a.t[-1] <= MAX_MISS_S]
        taken = {b for track in still if (b := _extend(track, k, t, blobs)) is not None}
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
