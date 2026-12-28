"""The rule-based serve detector: serves from where people stand (DESIGN 6.6 steps 7 and 9).

Before every serve the four players hold a formation. The serving team stands back at its
baseline. On the receiving team the receiver stands behind the baseline, diagonal from the
server, and the receiver's partner waits in front of them, often at the kitchen line. `stance`
reads that formation from one frame's foot points in court feet. A low camera often cuts off the
near receiver, so the receiver may be missing: their partner alone in front of a team that
stands back still says who serves and from which side. It cuts off a near serving player just
as often, so one of those two may be missing instead. The far receiver, back with their partner
in front, then says who serves and from which side (#239). The near player who is left is the
server when they stand on that side, and otherwise the server is out of view. A receiver with no
partner in view says little: on dev that reading named the wrong half or side at 18 of the 21
serves it found whose half gold gives, because the team that stands back may also be receiving
(#233).

`find_serves` finds runs of frames with the same formation, and a run that lasts long enough is
a serve. Players also pass through formations between rallies, on the way back to their places.
Two serves can't follow each other faster than a rally and the walk back, so when two runs are
too close, the later one is the serve. It keeps the times of the formations dropped for it,
because the pace of them all tells practice from a game (`game_mode`).

The formation lasts past the serve hit: the serving team waits for the return to bounce, and
the receiver only runs to the kitchen after the return. So the serve is put `lead` seconds
before the run's last frame.

All constants but `SERVE_LEAD_S` and `LONE_KITCHEN_FT` were tuned together on dev rally gold
(K6, #233) with a grid, before a lone near serving player counted. The score is the F1 of
detected serves paired one to one with gold serves within 3 s, on 14 of the 19 calibrated dev
cameras (602 gold serves). The pick scores 0.792, and the F1 values below change one constant
and keep the others. The top of the grid is flat, and settings with a higher `KITCHEN_FT` name
the wrong half more often. The other 5 cameras were scored once, for the final pick. Test stays
the held-out check.

Court coordinates follow docs/COURT.md, and sides follow `serve_check.split_server`: each
player's own left and right. Every threshold is in feet or seconds of frame time, never pixels.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from statistics import median

from dinkdata.contracts.common import Side
from dinkdata.court.zones import CENTRE_X, NET_Y, Half, Point, other_half
from dinkdata.players.serve_check import halves, split_server

DEEP_FT = 19.0
"""Both serving players stand this far from the net or farther. The baseline is 22 ft from the
net, and the kitchen line 7 ft. Tuned on dev (#233) over 17 to 22, and it kept its value from
#160: F1 is 0.780 at 18 and 0.788 at 20."""
RECEIVER_FT = 22.0
"""The receiver stands this far from the net or farther, on the baseline or behind it. A
receiver steps back for a deep serve, and a cut below the baseline lets in people who stand
around between rallies. Tuned on dev (#233) over 19 to 23: F1 is 0.773 at 21 and 0.786 at 23.
Before, `DEEP_FT` also set the receiver's place."""
KITCHEN_FT = 20.0
"""The receiver's partner waits this close to the net or closer. They stand anywhere in front of
the receiver, and a far partner often reads several feet too deep. Tuned on dev (#233) from 17
over 15 to 21: F1 is 0.774 at 17 and 0.795 at 21, which names the wrong half more often. It must
stay below `RECEIVER_FT`, or one player could count as both back and in front. It is above
`DEEP_FT`, so now and then both halves fit, and `stance` then reads no formation."""
LONE_KITCHEN_FT = 14.0
"""`KITCHEN_FT` when only one near serving player is seen. That frame shows one player fewer, so
the far pair must look more clearly like a receiver and their partner. Tried on dev (#239) from
12 to 20, and the F1 is flat: 0.798 at 12, 0.802 at 14, 0.803 at 17 and 0.806 at 20. 14 was
picked by hand after full runs, because fewer settled rally winners were right above it: 37 of
42 at 14, 35 of 41 at 17 and 34 of 41 at 20. The same serves chose it and scored it."""
MIN_FORMATION_S = 1.25
"""A formation must hold this long to count as a serve, from its first frame to its last.
Tuned on dev (#233) over 0.5 to 2.0, and it kept its value from #160: F1 is 0.781 at 1.0 and
0.794 at 1.5, which finds fewer serves."""
MAX_GAP_S = 3.0
"""A formation run survives frames without it for up to this long, such as missed detections.
Tuned on dev (#233) from 2.0 over 1.0 to 4.0: F1 is 0.780 at 2.0 and 0.789 at 4.0."""
MIN_SERVE_GAP_S = 7.0
"""Two serves are at least this far apart, by their formations' times. Of two formations that
are closer, the later one is the serve. On the 14 cameras 99% of gold serves come 7.9 s or
more after the one before. Tuned on dev (#233) over 5 to 8: F1 is 0.788 at 6 and 0.790 at 8.
Without this rule 73% of detected serves are correct, not 79%."""
SERVE_LEAD_S = 2.25
"""Seconds from the serve hit to the formation's last frame. Tuned on dev (#160) from 1.5,
the first guess, over 0.5 to 3.0. With #160's rules the formation's last frame came 0.9 to 4.3 s
after the serve on dev (10th to 90th percentile), so no single lead puts most serves within
0.5 s. #233 changed the rules, and it and #223 left the lead alone. Tried again for #304 on the 17
tuning cameras, on the rally labels corrected in December 2026 (K20), over 1.0 to 3.5: with one
camera left out in turn, all 17 picks kept 2.25."""


@dataclass(frozen=True)
class People:
    """The people on our court in one sampled frame, by their foot points in court feet."""

    frame: int
    t: float
    feet: Sequence[Point]


@dataclass(frozen=True)
class Stance:
    """One frame's serve formation. The people are indices into that frame's feet."""

    half: Half
    """The serving team's half."""
    side: Side
    """The server's side."""
    server: int | None
    """None when the server is out of view. Then the partner is seen."""
    partner: int | None
    """None when the server's partner is out of view. Then the server is seen."""
    receiver: int | None
    """None when the receiver is out of view, or the detector missed them."""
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
    dropped_t: tuple[float, ...] = ()
    """The times of the earlier formations dropped because this one came too soon after."""


def from_net(point: Point) -> float:
    """How far a foot point is from the net, in feet."""
    return abs(point[1] - NET_Y)


def side_of(point: Point, half: Half) -> Side:
    """The side of the centre line, from the view of a player in `half`."""
    rightness = point[0] - CENTRE_X if half == "near" else CENTRE_X - point[0]
    return "right" if rightness >= 0 else "left"


def stance(feet: Sequence[Point]) -> Stance | None:
    """The serve formation in one frame's foot points, or None when there is none, or when
    either team could be the one serving."""
    near, far = _serving_from(feet, "near"), _serving_from(feet, "far")
    return None if near and far else near or far


def _serving_from(feet: Sequence[Point], half: Half) -> Stance | None:
    """The formation with the team on `half` serving, or None when the feet don't fit it."""
    by_half = halves(feet)
    serving, receiving = by_half[half], by_half[other_half(half)]
    if not serving or not all(from_net(feet[i]) >= DEEP_FT for i in serving):
        return None
    lone = len(serving) == 1
    kitchen = LONE_KITCHEN_FT if lone else KITCHEN_FT
    back = [i for i in receiving if from_net(feet[i]) >= RECEIVER_FT]
    front = [i for i in receiving if from_net(feet[i]) <= kitchen]
    if len(front) != 1 or len(back) != len(receiving) - 1:
        return None
    if lone and (half == "far" or not back):
        return None
    receiver = back[0] if back else None
    if receiver is not None:
        side = side_of(feet[receiver], other_half(half))
    else:  # the receiver stands on the other side from their partner
        side = "left" if side_of(feet[front[0]], other_half(half)) == "right" else "right"
    server: int | None
    partner: int | None
    if lone:
        on_side = side_of(feet[serving[0]], half) == side
        server, partner = (serving[0], None) if on_side else (None, serving[0])
    else:
        s, p = split_server([feet[i][0] for i in serving], half, side)
        server, partner = serving[s], serving[p]
    return Stance(half, side, server, partner, receiver, front[0])


def _settle_lone(
    frames: Sequence[People], run: Sequence[tuple[int, Stance]]
) -> tuple[tuple[int, Stance], ...]:
    """The run with each lone serving player in one role. `stance` takes the role from the side
    of the centre line, frame by frame, so one person who steps over it would count as two.
    Where the run also shows both players, a lone one is the server only when they are on the
    serving side and nearer to the server's place than to the partner's. A wrong name is worse
    than an unknown server, so this only ever turns a server into a partner. Otherwise the run
    shows one person, in the role of most of its frames."""
    both = [(i, s) for i, s in run if s.server is not None and s.partner is not None]
    servers = sum(s.server is not None for _, s in run)
    at = {}
    if both:
        for role in ("server", "partner"):
            at[role] = median(frames[i].feet[getattr(s, role)][0] for i, s in both)
    settled = []
    for i, s in run:
        if s.server is None or s.partner is None:
            person = s.partner if s.server is None else s.server
            assert person is not None
            if both:
                x = frames[i].feet[person][0]
                nearer = abs(x - at["server"]) <= abs(x - at["partner"])
                serves = s.server is not None and nearer
            else:
                serves = servers > len(run) / 2
            s = replace(s, server=person if serves else None, partner=None if serves else person)
        settled.append((i, s))
    return tuple(settled)


def _drop_too_close(serves: list[FoundServe]) -> list[FoundServe]:
    """The serves with no two closer than `MIN_SERVE_GAP_S`. The closest pair goes first, and
    loses its earlier serve. The later one keeps its own time, and adds the dropped serve's time
    and any it held to `dropped_t`."""
    kept = list(serves)
    while len(kept) > 1:
        gaps = [after.t - before.t for before, after in zip(kept, kept[1:], strict=False)]
        closest = min(range(len(gaps)), key=gaps.__getitem__)
        if gaps[closest] >= MIN_SERVE_GAP_S - 1e-9:
            break
        gone = kept.pop(closest)
        after = kept[closest]
        kept[closest] = replace(after, dropped_t=(*gone.dropped_t, gone.t, *after.dropped_t))
    return kept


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
                    stances=_settle_lone(frames, run),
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
    return _drop_too_close(serves)
