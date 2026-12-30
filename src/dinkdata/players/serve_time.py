"""When a serve is hit, from the ball (DESIGN 6.6 steps 7 and 9, K6).

The serve formation lasts past the hit: the serving team waits for the return to bounce, and the
receiver only runs to the kitchen after the return. With #160's rules its last frame came 0.9
to 4.3 s after the hit on dev, so `formation.SERVE_LEAD_S` alone puts few serves within 0.5 s.
This module looks for a signal at the hit itself, inside the formation.

The ball comes first. A flight leaves the server's area during the formation when a real
detection near the server's box is followed by detections that move away from it without a long
gap. The hit is the flight's last detection still near the server. Distances are measured from
the server's box and divided by its height, so they scale with how far the server stands from the
camera. No threshold is in pixels.

A formation often shows more than one flight. Players bounce the ball or send it back over the
net before the serve, and the server hits again later in the rally. So the serve is the last
flight that goes over the net, which `flights.find_flights` tells. Of flights over the net that
follow each other within `SAME_RALLY_S`, the first is the serve and the others are later shots of
its rally (#328). When no flight is seen to go over the net, the last one is the serve.

When no flight leaves the server, the serve keeps the formation's time. A fallback to the
server's arm, where a wrist moves fastest between two sampled frames, was tried on dev for
#188. It timed fewer serves within 0.5 s than the formation on the held-out cameras at every
speed threshold, so it isn't used.

Times come from frame timestamps: a refined serve takes the frame and `t` of a ball row, never
a time computed from a frame rate (ADR 0005).

The constants were tuned on the dev cameras not held out for #188 and checked on the five held
out, by serve start within 0.5 s and by rally pairs with start and end both within 0.5 s. Those
labels were late (K20). `HIT_LEAD_S` places the serve on the clock, so it was tuned again on the
corrected labels (#304).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pyarrow as pa

from dinkdata.ball import REAL_DETECTION_CONF

NEAR_BOXES = 3.0
"""A ball this close to the server's box, in box heights, is in the server's hand, on the
paddle or just off it. 1 and 2 timed fewer serves on dev."""
AWAY_BOXES = 1.0
"""A flight leaves the server when it gets this much farther from the box, in box heights, than
where it was last near the server."""
FLIGHT_S = 0.6
"""How long after the last near detection the flight has to get `AWAY_BOXES` away. 1.2 gave
the same serves on dev."""
FLIGHT_GAP_S = 0.8
"""The longest gap between two detections of one flight. The tracker loses the ball for a few
frames as it leaves the paddle, so 0.2 and 0.5 timed fewer serves on dev."""
SEARCH_BEFORE_S = 1.5
"""The hit is looked for from this long before the formation's first frame, because the
formation is sometimes first seen after the hit. 0 and 3 timed fewer serves on dev."""
HIT_LEAD_S = 0.7
"""The hit comes this long before the flight's last detection near the server, because the
tracker often misses the ball next to a player. Tuned for #304 on the 17 tuning cameras, on the
rally labels corrected in December 2026 (K20), over -0.2 to 0.9, by the gold serves found within
0.5 s: 388 of 775 at 0.3, the value from the late labels, and 469 at 0.7. With one camera left out
in turn, 16 of 17 picks were 0.7 and one was 0.6."""

TRIP_S = 0.5
"""A trip over the net (`flights.Flight`) from the server's half belongs to the flight whose hit is
nearest to its start, when the two are this close. They read the same moment in different ways.
Tried for #328 from 0.2 to 1.2: 0.2 and 0.3 timed 4 and 2 fewer serves within 0.5 s, and 0.8 and
1.2 the same number."""
SAME_RALLY_S = 4.0
"""Two flights over the net from the server that are closer than this are a serve and a later shot
of its rally. Tuned for #328 on the 17 tuning cameras, over 0 to 8 s, by the gold serves found
within 0.5 s: 489 of 775 at 0, 493 at 4 to 6 and 490 at 8, against 469 for the first flight. With
one camera left out in turn, 16 of 17 picks were 4 and one was 5, and they timed 492."""

Source = Literal["ball", "formation"]


@dataclass(frozen=True)
class BallSeen:
    """The rows of ball.parquet where the tracker detected the ball, in time order: visible,
    not interpolated, and at least `REAL_DETECTION_CONF` confident."""

    frame: np.ndarray
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    clock_frame: np.ndarray
    """Every row's frame, seen or not, so a time can be put on a real frame."""
    clock_t: np.ndarray

    def frame_at(self, t: float) -> tuple[int, float]:
        """The frame and t of the last row at or before `t`, or the first row."""
        i = max(int(np.searchsorted(self.clock_t, t + 1e-9)) - 1, 0)
        return int(self.clock_frame[i]), float(self.clock_t[i])


def ball_seen(ball: pa.Table, *, conf_floor: float = REAL_DETECTION_CONF) -> BallSeen:
    """The real detections in a ball.parquet table."""
    visible = ball.column("visible").to_numpy(zero_copy_only=False)
    interpolated = ball.column("interpolated").to_numpy(zero_copy_only=False)
    conf = ball.column("conf").to_numpy()
    keep = visible & ~interpolated & (conf >= conf_floor)
    every_t = ball.column("t").to_numpy()
    t = every_t[keep]
    order = np.argsort(t, kind="stable")
    clock = np.argsort(every_t, kind="stable")

    def col(name: str) -> np.ndarray:
        return ball.column(name).to_numpy(zero_copy_only=False)[keep][order]

    return BallSeen(
        frame=col("frame").astype(np.int64),
        t=t[order],
        x=col("x").astype(np.float64),
        y=col("y").astype(np.float64),
        clock_frame=ball.column("frame").to_numpy()[clock].astype(np.int64),
        clock_t=every_t[clock],
    )


@dataclass(frozen=True)
class ServerView:
    """The server in one sampled frame of the formation, from players.parquet."""

    t: float
    box: tuple[float, float, float, float]
    """x1, y1, x2, y2 in pixels."""


@dataclass(frozen=True)
class ServeTime:
    frame: int
    t: float
    source: Source


def _box_distance(x: float, y: float, box: Sequence[float]) -> float:
    """How far a point is from a box, in box heights. 0 inside it."""
    x1, y1, x2, y2 = box
    dx = max(x1 - x, 0.0, x - x2)
    dy = max(y1 - y, 0.0, y - y2)
    return float(np.hypot(dx, dy)) / max(y2 - y1, 1e-9)


def ball_hits(
    views: Sequence[ServerView],
    ball: BallSeen,
    start_t: float,
    end_t: float,
    *,
    near: float = NEAR_BOXES,
    away: float = AWAY_BOXES,
    flight_s: float = FLIGHT_S,
    gap_s: float = FLIGHT_GAP_S,
) -> list[tuple[int, float]]:
    """The frame and t of each ball detection near the server, from `start_t` to `end_t`, after
    which the ball flies away from them, in time order. A flight that leaves after `end_t` doesn't
    count, so a serve time never passes the end of its formation."""
    if not views:
        return []
    lo = int(np.searchsorted(ball.t, start_t - 1e-9))
    hi = int(np.searchsorted(ball.t, end_t + flight_s + 1e-9))
    if hi <= lo:
        return []
    view_t = np.array([v.t for v in views])

    def box_at(t: float) -> Sequence[float]:
        i = int(np.argmin(np.abs(view_t - t)))
        return views[i].box

    t = ball.t[lo:hi]
    dist = np.array([_box_distance(ball.x[k], ball.y[k], box_at(ball.t[k])) for k in range(lo, hi)])
    hits: list[tuple[int, float]] = []
    for i in range(len(t)):
        if t[i] > end_t + 1e-9:
            break
        if dist[i] > near or (hits and t[i] <= hits[-1][1]):
            continue
        last_near = i
        for j in range(i + 1, len(t)):
            if t[j] - t[j - 1] > gap_s + 1e-9 or t[j] - t[last_near] > flight_s + 1e-9:
                break
            if dist[j] <= near:
                last_near = j
            elif dist[j] >= dist[last_near] + away:
                if t[last_near] <= end_t + 1e-9:
                    k = lo + last_near
                    hits.append((int(ball.frame[k]), float(ball.t[k])))
                break
    return hits


def _serve_hit(hits: Sequence[tuple[int, float]], trips: Sequence[float]) -> tuple[int, float]:
    """Which of the flights that leave the server is the serve. `trips` are the times at which the
    ball leaves the server's half on its way over the net."""
    started = [(t, min(hits, key=lambda hit: abs(hit[1] - t))) for t in trips]
    over = sorted({hit for t, hit in started if abs(hit[1] - t) <= TRIP_S + 1e-9})
    if not over:
        return hits[-1]
    k = len(over) - 1
    while k and over[k][1] - over[k - 1][1] < SAME_RALLY_S - 1e-9:
        k -= 1
    return over[k]


def serve_time(
    views: Sequence[ServerView],
    ball: BallSeen | None,
    *,
    start_t: float,
    end_t: float,
    formation: tuple[int, float],
    not_before: float = -np.inf,
    trips: Sequence[float] = (),
) -> ServeTime:
    """When the serve whose formation runs from `start_t` to `end_t` was hit: from the ball,
    else `formation`, the frame and t the formation gives.

    The ball is looked for from `SEARCH_BEFORE_S` before the formation, but never at or before
    `not_before`, the end of the previous formation, so two serves can't share a flight. `trips`
    tells which of several flights is the serve (`_serve_hit`). The hit is put `HIT_LEAD_S` before
    the flight's last detection near the server."""
    if ball is not None:
        search_t = max(start_t - SEARCH_BEFORE_S, not_before + 1e-6)
        hits = ball_hits(views, ball, search_t, end_t)
        if hits:
            hit = _serve_hit(hits, trips)
            frame, t = ball.frame_at(hit[1] - HIT_LEAD_S)
            if t < search_t:
                frame, t = hit
            return ServeTime(frame, t, "ball")
    return ServeTime(*formation, "formation")
