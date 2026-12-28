"""Event spotter v0: rule candidates from the ball track and the players' wrists (DESIGN 6.7).

A ball in flight follows a smooth curve. A hit, a bounce or the net changes its velocity at
once, so a candidate is a frame where the curves fitted on each side disagree. Each side is a
quadratic over up to SIDE_FRAMES frames, as gravity bends the path. The tracker often loses
the ball at a hit (K14), so a hit usually sits in a gap between two flights. When the two
flights' curves meet inside the gap, the meeting point is a candidate. A flight's start or end
that meets no other flight is a candidate too: the ball left or reached a paddle, the net or
the floor.

The kind of a candidate follows the change of velocity. A bounce can only push the ball up off
the floor, so its kick points up in the picture. A hit can push it anywhere, and has a wrist
near the ball. A ball that stops in the picture of the net is a net event. A wrist close to the
ball raises a candidate's hit probability and picks the hitter, but makes no candidate of its
own: a hit the camera sees changes the ball's velocity, so it is already a candidate.

Every length is in ball widths and every time comes from the frame timestamps, so no threshold
is in pixels and nothing uses a fixed frame rate.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from dinkdata.ball import REAL_DETECTION_CONF
from dinkdata.ball.flights import MEET
from dinkdata.contracts.candidates import CANDIDATES, CandidateRow
from dinkdata.contracts.tables import column
from dinkdata.events.view import CourtView
from dinkdata.events.wrists import Wrists

SIDE_FRAMES = 5
"""Each side's curve uses up to this many frames. DESIGN 6.7 looks 10 frames each side, but a
ball near the camera bends with perspective, and over 10 frames a quadratic misses that bend
by more than a ball width. Over 5 it misses by a fraction."""
MIN_SIDE_POINTS = 3
"""Fewer points than this on a side give no velocity worth comparing."""
MAX_MISS_S = 0.12
"""A longer gap with no sure ball ends a flight. The value is from the rule-based tracker, which
never linked across a longer one. It hasn't been tuned for the trained tracker."""
KICK_S = 0.1
"""A kick is how far apart the two sides' curves get this long after the candidate."""
KICK_BALLS = 1.0
"""A kick of a ball width or more is a candidate. Tracker noise is a fraction of a width."""
MAX_GAP_S = 1.0
"""Two flights further apart than this are never joined. A rally shot takes about a second."""
REACH_BACK_S = 0.3
"""How far past a flight's end a wrist is looked for: the tracker fills gaps up to 10 frames."""
ENDPOINT_CONF = 0.5
"""A flight's start or end is weaker evidence than a kink seen on both sides."""
STOPPED = 0.5
"""A ball that keeps less than this share of its speed has stopped, as in the net."""
NEAR_PRIOR = 0.5
"""Without wrists, the most of a candidate's probability that goes to a hit."""
NEAR_ENOUGH = float(np.exp(-1.0))
"""A flight's end moves to a wrist only when the curve passes within REACH_FT of it."""
MERGE_FRAMES = 2
"""Candidates this close are one event, the frames eval pairs within (docs/EVAL.md)."""


@dataclass(frozen=True)
class Candidate:
    """One candidate, with what the decoder needs beyond the candidates.parquet row."""

    frame: int
    t: float
    p_hit: float
    p_bounce: float
    p_net: float
    hitter: tuple[float, float, float, float] | None
    xy: tuple[float, float] | None
    """The ball's pixel at the candidate, seen or from the curves. None if unknown."""

    @property
    def conf(self) -> float:
        return min(1.0, self.p_hit + self.p_bounce + self.p_net)

    def row(self) -> CandidateRow:
        return CandidateRow(
            frame=self.frame,
            t=self.t,
            conf=self.conf,
            p_hit=self.p_hit,
            p_bounce=self.p_bounce,
            p_net=self.p_net,
            hitter=self.hitter,
        )


@dataclass(frozen=True)
class _Fit:
    """A quadratic, or a line for few points, in seconds from `at`."""

    at: float
    x: np.ndarray
    y: np.ndarray

    def pos(self, t: float | np.ndarray) -> np.ndarray:
        dt = np.asarray(t, dtype=float) - self.at
        return np.stack([np.polyval(self.x, dt), np.polyval(self.y, dt)], axis=-1)

    def vel(self, t: float) -> np.ndarray:
        dt = t - self.at
        return np.array([np.polyval(np.polyder(self.x), dt), np.polyval(np.polyder(self.y), dt)])


def _fit(t: np.ndarray, xy: np.ndarray, at: float) -> _Fit:
    degree = 2 if len(t) > MIN_SIDE_POINTS else 1
    return _Fit(at, np.polyfit(t - at, xy[:, 0], degree), np.polyfit(t - at, xy[:, 1], degree))


def spot(ball: pa.Table, view: CourtView, wrists: Wrists | None) -> list[Candidate]:
    """The candidates in a ball.parquet table, in frame order."""
    frames, times = column(ball, "frame"), column(ball, "t")
    xs = ball.column("x").to_numpy(zero_copy_only=False)
    ys = ball.column("y").to_numpy(zero_copy_only=False)
    rows = np.flatnonzero(sure_rows(ball))
    found: list[Candidate] = []
    flights = _flights(rows, times)
    spotter = _Spotter(frames, times, np.column_stack([xs, ys]).astype(float), view, wrists)
    pieces: list[tuple[np.ndarray, np.ndarray]] = []
    for flight in flights:
        kinks = spotter.kinks(flight)
        found += kinks
        cuts = [c.frame for c in kinks]
        last = flight[frames[flight] >= max(cuts)] if cuts else flight
        first = flight[frames[flight] <= min(cuts)] if cuts else flight
        pieces.append((first, last))
    for before, after in zip([None, *pieces], [*pieces, None], strict=True):
        found += spotter.joins(
            None if before is None else before[1], None if after is None else after[0]
        )
    return merge(found)


def sure_rows(ball: pa.Table) -> np.ndarray:
    """Which rows of a ball.parquet table are real detections (`REAL_DETECTION_CONF`)."""
    return (
        column(ball, "visible")
        & ~column(ball, "interpolated")
        & (column(ball, "conf") >= REAL_DETECTION_CONF)
    )


def candidates_table(candidates: Sequence[Candidate]) -> pa.Table:
    return CANDIDATES.table([c.row() for c in candidates])


def _flights(rows: np.ndarray, times: np.ndarray) -> list[np.ndarray]:
    """Runs of sure rows with no gap longer than MAX_MISS_S."""
    if not len(rows):
        return []
    breaks = np.flatnonzero(np.diff(times[rows]) > MAX_MISS_S) + 1
    return [f for f in np.split(rows, breaks) if len(f) >= MIN_SIDE_POINTS]


def merge(found: list[Candidate]) -> list[Candidate]:
    """One candidate per event: the strongest of any within MERGE_FRAMES of each other."""
    kept: list[Candidate] = []
    for c in sorted(found, key=lambda c: -c.conf):
        if all(abs(c.frame - k.frame) > MERGE_FRAMES for k in kept):
            kept.append(c)
    return sorted(kept, key=lambda c: c.frame)


@dataclass(frozen=True)
class _Spotter:
    frames: np.ndarray
    times: np.ndarray
    xy: np.ndarray
    view: CourtView
    wrists: Wrists | None

    def kinks(self, flight: np.ndarray) -> list[Candidate]:
        """Frames inside a flight where the curves on the two sides disagree."""
        kicks, support = np.zeros(len(flight)), np.zeros(len(flight))
        velocities: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(flight)
        for j, row in enumerate(flight):
            frame = self.frames[row]
            left = flight[(self.frames[flight] >= frame - SIDE_FRAMES) & (flight <= row)]
            right = flight[(self.frames[flight] <= frame + SIDE_FRAMES) & (flight >= row)]
            if len(left) < MIN_SIDE_POINTS or len(right) < MIN_SIDE_POINTS:
                continue
            t = float(self.times[row])
            v_in = _fit(self.times[left], self.xy[left], t).vel(t)
            v_out = _fit(self.times[right], self.xy[right], t).vel(t)
            velocities[j] = (v_in, v_out)
            width = float(self.view.ball_width(self.xy[row])[0])
            kicks[j] = np.linalg.norm(v_out - v_in) * KICK_S / width
            support[j] = min(len(left), len(right)) / (SIDE_FRAMES + 1)
        out = []
        for j, row in enumerate(flight):
            pair = velocities[j]
            # A side that reaches over a real kink disagrees too, so only the strongest kink
            # within one side's reach is kept.
            near = kicks[max(0, j - SIDE_FRAMES) : j + SIDE_FRAMES + 1]
            if pair is None or kicks[j] < KICK_BALLS or kicks[j] < near.max():
                continue
            conf = (1 - float(np.exp(-kicks[j] / KICK_BALLS))) * support[j]
            out.append(self._candidate(row, float(self.times[row]), self.xy[row], *pair, conf))
        return out

    def joins(self, before: np.ndarray | None, after: np.ndarray | None) -> list[Candidate]:
        """Candidates in the gap between two flights, or at a flight's open end."""
        if before is not None and after is not None:
            gap = self.times[after[0]] - self.times[before[-1]]
            if gap <= MAX_GAP_S:
                met = self._meet(before, after)
                if met is not None:
                    return [met]
        out = []
        if before is not None:
            out.append(self._end(before, forward=True))
        if after is not None:
            out.append(self._end(after, forward=False))
        return out

    def _side(self, flight: np.ndarray, *, last: bool) -> np.ndarray:
        edge = self.frames[flight[-1] if last else flight[0]]
        if last:
            return flight[self.frames[flight] >= edge - SIDE_FRAMES]
        return flight[self.frames[flight] <= edge + SIDE_FRAMES]

    def _meet(self, before: np.ndarray, after: np.ndarray) -> Candidate | None:
        """Where the curves of two flights come closest in the gap between them, if they meet
        within MEET ball widths and the velocity changes there."""
        a, b = self._side(before, last=True), self._side(after, last=False)
        fit_a = _fit(self.times[a], self.xy[a], float(self.times[before[-1]]))
        fit_b = _fit(self.times[b], self.xy[b], float(self.times[after[0]]))
        gap = np.arange(before[-1], after[0] + 1)
        apart = np.linalg.norm(fit_a.pos(self.times[gap]) - fit_b.pos(self.times[gap]), axis=1)
        k = int(np.argmin(apart))
        row, t = int(gap[k]), float(self.times[gap[k]])
        xy = (fit_a.pos(t) + fit_b.pos(t)) / 2
        width = float(self.view.ball_width(xy)[0])
        miss = apart[k] / width
        v_in, v_out = fit_a.vel(t), fit_b.vel(t)
        kick = np.linalg.norm(v_out - v_in) * KICK_S / width
        if miss > MEET or kick < KICK_BALLS:
            return None
        conf = (1 - float(np.exp(-kick / KICK_BALLS))) * (1 - miss / MEET / 2)
        return self._candidate(row, t, xy, v_in, v_out, conf, lost=True)

    def _end(self, flight: np.ndarray, *, forward: bool) -> Candidate:
        """A flight's open end. With wrists, the frame within REACH_BACK_S past the end where
        the curve comes nearest a wrist, else the end itself."""
        side = self._side(flight, last=forward)
        edge = flight[-1] if forward else flight[0]
        fit = _fit(self.times[side], self.xy[side], float(self.times[edge]))
        row, t, xy = int(edge), float(self.times[edge]), self.xy[edge]
        near = 0.0
        if self.wrists is not None:
            reach = self.times[edge] + (REACH_BACK_S if forward else -REACH_BACK_S)
            lo, hi = sorted((self.times[edge], reach))
            span = np.flatnonzero((self.times >= lo) & (self.times <= hi))
            best = (0.0, row)
            for k in span:
                closeness = self.wrists.closeness(float(self.times[k]), fit.pos(self.times[k]))
                if closeness.max(initial=0.0) > best[0]:
                    best = (float(closeness.max()), int(k))
            if best[0] >= NEAR_ENOUGH:
                near, row = best
                t, xy = float(self.times[row]), fit.pos(self.times[row])
        v = fit.vel(float(self.times[edge]))
        stopped = np.zeros(2)
        v_in, v_out = (v, stopped) if forward else (stopped, v)
        return self._candidate(
            row, t, xy, v_in, v_out, ENDPOINT_CONF, near=near, end=True, lost=True
        )

    def _candidate(
        self,
        row: int,
        t: float,
        xy: np.ndarray,
        v_in: np.ndarray,
        v_out: np.ndarray,
        conf: float,
        *,
        near: float | None = None,
        end: bool = False,
        lost: bool = False,
    ) -> Candidate:
        """Split `conf` between hit, bounce and net from the kick and the wrists.

        Without wrists the hit's share is half of what the kick doesn't explain as a bounce, or
        half for a ball lost in a gap, since most gaps hide a hit (K14). A wrist near the ball
        raises it to how near the wrist is, and never lowers it. A bounce takes the upward part
        of what is left. A flight's open end is no bounce: the floor doesn't stop a ball."""
        xy = np.asarray(xy, dtype=float)
        kick = v_out - v_in
        size = float(np.linalg.norm(kick))
        up = float(np.clip(-kick[1] / size, 0.0, 1.0)) if size > 0 else 0.0
        stopped = np.linalg.norm(v_out) < STOPPED * np.linalg.norm(v_in)
        net = 1.0 if stopped and bool(self.view.at_net(xy)[0]) else 0.0
        hitter = None
        if self.wrists is not None:
            closeness = self.wrists.closeness(t, xy)
            if near is None:
                near = float(closeness.max(initial=0.0))
            total = float(closeness.sum())
            hitter = tuple(closeness / total) if total > 0 else (0.25, 0.25, 0.25, 0.25)
        prior = NEAR_PRIOR if lost else NEAR_PRIOR * (1 - up)
        hit_share = prior if near is None else max(near, prior)
        bounce_share = 0.0 if end else (1 - hit_share) * up
        hit_share, bounce_share = hit_share * (1 - net), bounce_share * (1 - net)
        p_hit = conf * hit_share
        return Candidate(
            frame=int(self.frames[row]),
            t=float(t),
            p_hit=p_hit,
            p_bounce=conf * bounce_share,
            p_net=conf * net,
            hitter=hitter if p_hit > 0 else None,  # type: ignore[arg-type]
            xy=(float(xy[0]), float(xy[1])) if np.isfinite(xy).all() else None,
        )
