"""The rule-based serve detector: serves from where people stand (DESIGN 6.6 steps 7 and 9).

Before every serve the four players hold a formation. The serving team stands back at its
baseline. On the receiving team the receiver stands back, diagonal from the server, and the
receiver's partner waits at the kitchen line. `stance` reads that formation from one frame's
foot points in court feet. `find_serves` finds runs of frames with the same formation, and a
run that lasts long enough is a serve.

The formation lasts past the serve hit: the serving team waits for the return to bounce, and
the receiver only runs to the kitchen after the return. So the serve is put `lead` seconds
before the run's last frame. The constants below were tuned on dev rally gold (K6, #160) with
a small grid. The pick has the best F1 of detected serves paired with gold serves within 0.5 s
on 14 of the 19 calibrated dev cameras, and it was checked on the other 5. Test stays the
held-out check.

Court coordinates follow docs/COURT.md, and sides follow `serve_check.split_server`: each
player's own left and right. Every threshold is in feet or seconds of frame time, never pixels.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from dinkdata.contracts.common import Side
from dinkdata.court.zones import CENTRE_X, NET_Y, Half, Point, other_half
from dinkdata.players.serve_check import halves, split_server

DEEP_FT = 19.0
"""A player this far from the net or farther stands back for the serve. The baseline is 22 ft
from the net, and the kitchen line 7 ft. Tuned on dev (K6) from 14, the first guess. Values
from 12 to 20 were tried, and 19 did best."""
KITCHEN_FT = 17.0
"""The receiver's partner waits this close to the net or closer. Tuned on dev (K6) from 11, the
first guess. Values from 9 to 17 were tried, and 16 and 17 did about as well: the partner
stands anywhere in front of the back players, not only at the kitchen line. It must stay below
`DEEP_FT`, or one player could count as both back and front."""
MIN_FORMATION_S = 1.25
"""A formation must hold this long to count as a serve, from its first frame to its last.
Tuned on dev (K6) from 1.0, the first guess. Values from 0.5 to 2.0 were tried, and 1.25 did
best."""
MAX_GAP_S = 2.0
"""A formation run survives frames without it for up to this long, such as a missed detection.
Tuned on dev (K6) from 0.5, the first guess. Values from 0.25 to 2.0 were tried. With the
other tuned constants, F1 within 0.5 s rose from 0.27 at 0.5 s to 0.29 at 2.0 s, on the tune
cameras and the held-out ones alike: a wider gap joins runs that missed detections split."""
SERVE_LEAD_S = 2.25
"""Seconds from the serve hit to the formation's last frame. Tuned on dev (K6) from 1.5, the
first guess. Values from 0.5 to 3.0 were tried. On dev the formation's last frame comes 0.9 to
4.3 s after the serve (10th to 90th percentile), so no single lead puts most serves within
0.5 s."""


@dataclass(frozen=True)
class People:
    """The people on our court in one sampled frame, by their foot points in court feet."""

    frame: int
    t: float
    feet: Sequence[Point]


@dataclass(frozen=True)
class Stance:
    """One frame's serve formation. The four people are indices into that frame's feet."""

    half: Half
    """The serving team's half."""
    side: Side
    """The server's side."""
    server: int
    partner: int
    receiver: int
    receiver_partner: int


@dataclass(frozen=True)
class FoundServe:
    frame: int
    t: float
    half: Half
    side: Side
    formation_start_t: float
    """When the formation began, before the serve. The rally before it is over by then."""
    stances: tuple[tuple[int, Stance], ...]
    """The run's frames that show the formation, as (index into the frames, stance)."""
    conf: float
    """The share of sampled frames in the run that show the formation."""


def _from_net(point: Point) -> float:
    return abs(point[1] - NET_Y)


def _side(point: Point, half: Half) -> Side:
    rightness = point[0] - CENTRE_X if half == "near" else CENTRE_X - point[0]
    return "right" if rightness >= 0 else "left"


def stance(feet: Sequence[Point]) -> Stance | None:
    """The serve formation in one frame's foot points, or None when there is none."""
    by_half = halves(feet)
    if len(by_half["near"]) != 2 or len(by_half["far"]) != 2:
        return None
    for half in ("near", "far"):
        serving, receiving = by_half[half], by_half[other_half(half)]
        if not all(_from_net(feet[i]) >= DEEP_FT for i in serving):
            continue
        back = [i for i in receiving if _from_net(feet[i]) >= DEEP_FT]
        front = [i for i in receiving if _from_net(feet[i]) <= KITCHEN_FT]
        if len(back) != 1 or len(front) != 1:
            continue
        receiver = back[0]
        side = _side(feet[receiver], other_half(half))
        s, p = split_server([feet[i][0] for i in serving], half, side)
        return Stance(half, side, serving[s], serving[p], receiver, front[0])
    return None


def find_serves(frames: Sequence[People], *, lead: float = SERVE_LEAD_S) -> list[FoundServe]:
    """Every serve in time-ordered sampled frames."""
    serves: list[FoundServe] = []
    run: list[tuple[int, Stance]] = []

    def close() -> None:
        if not run:
            return
        first, last = frames[run[0][0]], frames[run[-1][0]]
        if last.t - first.t >= MIN_FORMATION_S - 1e-9:
            target = max(last.t - lead, first.t)
            pick = max(
                (i for i in range(run[0][0], run[-1][0] + 1) if frames[i].t <= target + 1e-9),
                default=run[0][0],
            )
            sampled = run[-1][0] - run[0][0] + 1
            serves.append(
                FoundServe(
                    frame=frames[pick].frame,
                    t=frames[pick].t,
                    half=run[0][1].half,
                    side=run[0][1].side,
                    formation_start_t=first.t,
                    stances=tuple(run),
                    conf=len(run) / sampled,
                )
            )
        run.clear()

    for i, people in enumerate(frames):
        found = stance(people.feet)
        if found is None:
            if run and people.t - frames[run[-1][0]].t > MAX_GAP_S + 1e-9:
                close()
            continue
        if run and (
            (found.half, found.side) != (run[0][1].half, run[0][1].side)
            or people.t - frames[run[-1][0]].t > MAX_GAP_S + 1e-9
        ):
            close()
        run.append((i, found))
    close()
    return serves
