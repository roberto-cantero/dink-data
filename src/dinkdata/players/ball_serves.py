"""Serves the formation misses, found from the ball (DESIGN 6.6 step 7, #263). Owner: Marti.

`formation.find_serves` needs to see the players hold a serve formation. A camera that cuts off a
near player, or players who line up late, hide some serves from it. `add_ball_serves` looks for
those in the ball track. A missed serve is a trip of the ball from behind a baseline over the net
(`flights`), after a pause with no other trip.

The ball also goes over the net between rallies, when somebody sends it back to the server. So a
trip needs a second sign: the players who are seen stand as for a serve, no other serve is near,
and the next serve's formation hasn't begun. Asking for play after the trip as well was tried for
#263 and gave fewer right winners.

These serves only fill gaps. The serves the formation found stay as they are, and game mode is
decided before any is added, so the ball never turns a warmup into a game. A run whose serves all
have no ball after them gets none, because `build_games` keeps such serves only when the whole game
has no ball. No serve is added close to a formation that `mark_no_ball` marked either.

The team comes from the half the ball leaves and the ids of everyone in view, so it is known even
when the camera cuts off both serving players. The side is the receiver's when both receiving
players are in view, as in `formation`, and otherwise the one the ball starts from. On the tuning
cameras the receiver gave the right side at 35 of 40 such serves and the ball at 26 of 45.

The server is always unknown. The log names the player seen on that side, or else the most likely
one, with a `conf` that says it's a guess. Trusting the name when the player was seen there got the
near server right 13 times in 26 and the far one 13 in 22, and stricter rules did no better.

The constants marked as tuned were picked together on the 17 tuning cameras (#263), by the settled
gold rallies whose winner comes out right, among settings where no camera setup lost over 2 points.
With one camera left out in turn, 13 of the 17 picks were these.
"""

from collections import Counter
from collections.abc import Sequence
from statistics import median

import numpy as np
import pyarrow as pa

from dinkdata.contracts.common import PlayerId, Side, Team, team_of
from dinkdata.court.zones import NET_Y, Half, Point, other_half
from dinkdata.players.flights import Flight
from dinkdata.players.formation import from_net, side_of
from dinkdata.players.rallies import ServeCall
from dinkdata.players.serve_check import PAIRS, PARTNER, halves, split_server
from dinkdata.players.serve_time import BallSeen
from dinkdata.players.unknown import UNKNOWN_CONF

PAUSE_S = 3.0
"""No other trip over the net ends this soon before a serve. Tuned from 2, 3 and 5."""
MIN_APART_S = 7.0
"""No serve is added this close to another one. Tuned from 5 and 7. `formation.MIN_SERVE_GAP_S`
keeps formations as far apart."""
DEEP_FT = 17.0
"""The serving players who are seen stand this far from the net or farther, at the median. Tuned
from 15, 17, 19 and 21."""
BACK_FT = 21.0
"""The farther back of the receiving players who are seen stands at least this far from the net,
at the median. Tuned from 19, 21 and 22."""
BEFORE_S = 1.5
AFTER_S = 0.5
"""The players are read from this long before the ball leaves to this long after."""
READY_S = 1.0
"""The rally before ends at least this long before an added serve. A found serve uses the start of
its formation, which these serves don't have."""
BALL_SERVE_CONF = 0.6
"""The most an added serve's team gets. About 7 in 10 added serves in gold games are
real."""


FeetAndIds = tuple[list[Point], list[PlayerId | None]]
"""The foot points of one sampled frame, and who they belong to."""


class PeopleByFrame:
    """players.parquet by frame, for looking up a stretch of time."""

    def __init__(self, table: pa.Table) -> None:
        self.frames: list[FeetAndIds] = []
        times: list[float] = []
        previous = None
        columns = (table.column(c).to_pylist() for c in ("frame", "t", "foot_court", "player_id"))
        for frame, t, foot, player in zip(*columns, strict=True):
            if frame != previous:
                self.frames.append(([], []))
                times.append(t)
                previous = frame
            if foot is not None:
                self.frames[-1][0].append(tuple(foot))
                self.frames[-1][1].append(player)
        self.t = np.array(times)

    def around(self, t: float) -> list[FeetAndIds]:
        lo = int(np.searchsorted(self.t, t - BEFORE_S - 1e-9))
        hi = int(np.searchsorted(self.t, t + AFTER_S + 1e-9))
        return self.frames[lo:hi]


def add_ball_serves(
    calls: Sequence[ServeCall],
    flights: Sequence[Flight],
    ball: BallSeen,
    table: pa.Table,
    *,
    pause: float = PAUSE_S,
    apart: float = MIN_APART_S,
    deep: float = DEEP_FT,
    back: float = BACK_FT,
) -> list[ServeCall]:
    """One game run's serves, in time order, with those the ball shows between them."""
    if len(calls) < 2 or all(c.no_ball for c in calls):
        return list(calls)
    people = PeopleByFrame(table)
    taken = [c.t for c in calls]
    added: list[ServeCall] = []
    last_cross = -np.inf
    for flight in flights:
        quiet = flight.start_t - last_cross >= pause
        last_cross = max(last_cross, flight.cross_t)
        if not quiet or not calls[0].t < flight.start_t < calls[-1].t:
            continue
        if min(abs(flight.start_t - t) for t in taken) < apart:
            continue
        if any(c.formation_start_t <= flight.start_t < c.t for c in calls):
            continue
        frames = people.around(flight.start_t)
        if not lined_up(frames, flight.half, deep, back):
            continue
        serve = serve_from(flight, frames, ball)
        if serve is not None:
            added.append(serve)
            taken.append(serve.t)
    return sorted([*calls, *added], key=lambda c: c.t)


def lined_up(
    frames: list[FeetAndIds], half: Half, deep: float = DEEP_FT, back: float = BACK_FT
) -> bool:
    """Whether the players who are seen stand as for a serve from `half`."""
    serving, receiver = [], []
    for feet, _ in frames:
        by_half = halves(feet)
        if by_half[half]:
            serving.append(min(from_net(feet[i]) for i in by_half[half]))
        receiving = [from_net(feet[i]) for i in by_half[other_half(half)]]
        if receiving:
            receiver.append(max(receiving))
    return (not serving or median(serving) >= deep) and (not receiver or median(receiver) >= back)


def serve_from(flight: Flight, frames: list[FeetAndIds], ball: BallSeen) -> ServeCall | None:
    """The serve that `flight` starts, or None when nobody around it has an id."""
    half, receiving_half = flight.half, other_half(flight.half)
    team_a: Counter[Half] = Counter()
    sides: Counter[Side] = Counter()
    receivers: Counter[PlayerId] = Counter()
    for feet, ids in frames:
        by_half = halves(feet)
        for h, people in by_half.items():
            for i in people:
                player = ids[i]
                if player is not None:
                    team_a[h if team_of(player) == "A" else other_half(h)] += 1
        if len(by_half[receiving_half]) == 2:
            deepest = max(by_half[receiving_half], key=lambda i: from_net(feet[i]))
            sides[side_of(feet[deepest], receiving_half)] += 1
            player = ids[deepest]
            if player is not None:
                receivers[player] += 1
    if not team_a:
        return None
    a_half, votes = team_a.most_common(1)[0]
    team: Team = "A" if a_half == half else "B"
    side = sides.most_common(1)[0][0] if sides else side_of((flight.x, NET_Y), half)
    receiver = receivers.most_common(1)[0][0] if receivers else None
    if receiver is not None and team_of(receiver) == team:
        receiver = None
    frame, t = ball.frame_at(flight.start_t)
    return ServeCall(
        t=t,
        server=likely_server(frames, half, side, team),
        side=side,
        half=half,
        frame=frame,
        receiver=receiver,
        conf=UNKNOWN_CONF,
        team_conf=BALL_SERVE_CONF * votes / team_a.total(),
        formation_start_t=flight.start_t - READY_S,
        timed_by="ball",
    )


def likely_server(frames: list[FeetAndIds], half: Half, side: Side, team: Team) -> PlayerId:
    """The player seen most on the serving side, or else the partner of the one seen beside it."""
    server: Counter[PlayerId] = Counter()
    partner: Counter[PlayerId] = Counter()
    for feet, ids in frames:
        serving = halves(feet)[half]
        if len(serving) == 2:
            s, _ = split_server([feet[i][0] for i in serving], half, side)
            roles = {serving[s]: server, serving[1 - s]: partner}
        else:
            roles = {i: server if side_of(feet[i], half) == side else partner for i in serving}
        for i, role in roles.items():
            player = ids[i]
            if player is not None and team_of(player) == team:
                role[player] += 1
    if server:
        return server.most_common(1)[0][0]
    if partner:
        return PARTNER[partner.most_common(1)[0][0]]
    return PAIRS[team][0]
