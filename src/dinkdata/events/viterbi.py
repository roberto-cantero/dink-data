"""Rally grammar decoder: it weighs a whole rally's candidates at once (DESIGN 6.8, #321).

Viterbi goes through the candidates in time order and keeps, for every place the rally can be in,
the best way to get there. A place is who hit last, on which shot, and what the ball did since. At
each candidate the rally either takes it as a hit, a bounce or a net touch that the rules allow
there, or passes over it. So a later event can show that an earlier one was wrong.

A way's score adds up logarithms of probabilities: the spotter's for each candidate, whose wrist
was at the ball, where a bounce landed, and the settings in `Weights` for what is legal but
rare, for an event the spotter missed and for where a rally stops. Nothing here is trained.

- An event the rules need and no candidate showed is added at INSERTED_CONF: the serve, a hit
  between two events only the other team can explain, and the bounce of the serve or the return.
- A run that starts after the serve has it added at the rally's start. The rally's times stay.
- Plays that are legal but rare cost a penalty: a volleyed serve or return, a net cord, and playing
  on after a ball that looked out. A ball that hits a player, a replay and players who stop on a
  wrong call all look the same here: the events stop with the ball in play, so the rally ends with
  no reason. A kitchen volley reads as any volley, because no candidate says where the feet were.
- A touch with no place on the floor, such as one on a wall, leaves the end open. With
  `Scene.flights`, the ball's flight can show that it was `out` or `unreturned` (#352).
- Which half each team plays on comes from the players' feet. When it isn't known, both ways round
  are tried and the bounces decide.

Beside the best way, the same pass adds up every way. That gives how likely each end reason and each
winner is. An end reason below `Weights.sure` stays null, and the ball names a winner only when
both are sure.
`read_rally` returns the ball's winner. The events stage gives it to `pick_winner` when it has a
rule, as it does in `dink run`.
"""

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from dinkdata.contracts.common import Team, team_of
from dinkdata.contracts.events import EndReason, Event
from dinkdata.contracts.game_log import Rally
from dinkdata.court.zones import (
    CENTRE_X,
    FAR_KITCHEN_Y,
    LENGTH,
    NEAR_KITCHEN_Y,
    NET_Y,
    WIDTH,
    Half,
    in_service_court,
    other_half,
)
from dinkdata.events.candidate import Candidate
from dinkdata.events.decode import (
    INSERTED_CONF,
    NO_HITTER,
    Kind,
    Scene,
    _bounce,
    _close,
    _event,
    _floor,
    _hit,
    _hitter,
    _hitting_team,
    _place,
    _State,
)
from dinkdata.events.flight import Box, Touch
from dinkdata.events.wrists import PLAYER_IDS
from dinkdata.stats.compute import other_team


@dataclass(frozen=True)
class Weights:
    """The settings, as probabilities unless a name says otherwise. They were hand-set, and then
    each was tried at other values on the 10 silver games (#325). Only `dead_keep` and
    `missed_bounce` moved, because no other change helped enough."""

    accept: float = 0.25
    """A candidate this likely is as good taken as passed over, when nothing else speaks."""
    least: float = 0.15
    """The rules never make an event of a kind the spotter found less likely than this."""
    dead_keep: float = 0.9
    """What passing over a sure candidate costs before the serve and after the end, where balls
    also bounce and get hit."""
    serve_seen: float = 0.7
    """The rally's serve is among the candidates. Otherwise the run started late or it was
    missed."""
    serve_late_s: float = 3.0
    """Seconds after the rally's start at which a serve is 1/e as likely as at the start."""
    missed_hit: float = 0.1
    missed_bounce: float = 0.05
    volley: float = 0.5
    """A shot after the return is hit out of the air."""
    volleyed_early: float = 0.02
    """The serve or the return is hit out of the air, against the rules."""
    net_cord: float = 0.15
    """A ball that touched the net goes over."""
    unreturned: float = 0.1
    """A shot lands on the hitter's own half."""
    out: float = 0.15
    """A shot that crossed the net lands outside."""
    second_bounce: float = 0.5
    """A ball that landed in bounces again before anyone hits it."""
    stops_in_play: float = 0.2
    """The events stop while the ball is in play."""
    wrong_wrist: float = 0.05
    """The least the wrists can say for a team, since the nearest wrist can be the wrong one."""
    wrong_floor: float = 0.02
    """The least a floor point can say for a side of the net or of a line."""
    wrong_nothing: float = 0.05
    """The least likely that a candidate is nothing, however sure the spotter is."""
    net_blur_ft: float = 2.0
    line_blur_ft: float = 0.75
    """How far off a bounce's floor point usually is, at the net and at the lines."""
    shot_gap_s: float = 0.25
    """The least time between two hits."""
    bounce_gap_s: float = 0.5
    """The least time from the serve or the return to the next hit with a bounce between."""
    sure: float = 0.6
    """How likely an end reason must be before the rally gets it."""


WEIGHTS = Weights()
PRUNE = 30.0
"""A way this far behind the best one, as a logarithm, is dropped."""


@dataclass(frozen=True)
class BallWinner:
    """The rally's winner as the ball shows it, for `pick_winner` (DESIGN 6.9)."""

    team: Team
    conf: float
    """How likely that team won, over every way to read the rally."""


@dataclass(frozen=True)
class Reading:
    rally: Rally
    """The rally with its events and end reason. Its winner is still the serves'."""
    winner: BallWinner | None
    """None when it isn't sure how the rally ended, or who hit last."""


Phase = Literal["before", "air", "net", "in", "unplaced", "dead"]
"""What the ball did since the last hit: nothing yet, touched the net, landed in, or landed where
nobody could place it. `before` is before the serve and `dead` after the rally."""


@dataclass(frozen=True)
class _Place:
    phase: Phase
    shot: int
    """The last hit's shot, but 3 and 4 stand for every later odd and even one."""
    frame: int
    t: float
    """The last event's time."""
    a_half: Half | None
    """Team A's half."""
    served: bool
    """Whether the serve was a candidate. An added serve really happened earlier."""
    reason: EndReason | None = None


@dataclass(frozen=True)
class _Step:
    """One event of a way, and the steps before it."""

    kind: Kind
    frame: int
    c: Candidate | None
    """None for an added event."""
    before: "_Step | None"


@dataclass
class _Way:
    best: float
    total: float
    """The logarithm of the sum over every way to this place."""
    last: _Step | None


@dataclass(frozen=True)
class _Move:
    to: _Place
    cost: float
    kinds: tuple[Kind, ...]
    """The events it adds, the last one from the candidate."""


def read_rally(
    rally: Rally, candidates: Sequence[Candidate], scene: Scene, weights: Weights = WEIGHTS
) -> Reading:
    """The rally with its events and end reason, and the ball's winner beside it. The rest of the
    rally, with its times, winner and `conf`, stays."""
    window = [c for c in candidates if rally.start_frame <= c.frame <= rally.end_frame]
    place, way, ways = _search(rally, window, scene, weights)

    reason = place.reason
    if reason is not None and _share(ways, lambda p: p.reason == reason) < weights.sure:
        reason = None
    winner = None
    if reason is not None:
        team = _winner(rally, place)
        won = _share(ways, lambda p: p.reason is not None and _winner(rally, p) == team)
        if won >= weights.sure:
            winner = BallWinner(team, won)

    placed = _place(rally, _events(rally, way.last, scene), scene)
    done = placed.model_copy(update={"end_reason": reason}).model_dump(by_alias=True)
    return Reading(Rally.model_validate(done), winner)


def _share(ways: dict[_Place, _Way], wanted: Callable[[_Place], bool]) -> float:
    """The probability of the places that are `wanted`, among all the rally can end in."""
    top = max(w.total for w in ways.values())
    share = {p: math.exp(w.total - top) for p, w in ways.items()}
    return min(1.0, sum(s for p, s in share.items() if wanted(p)) / sum(share.values()))


def _winner(rally: Rally, place: _Place) -> Team:
    """`double_bounce` is won by the last hitter's team, and the other reasons are lost by it."""
    hitter = _hitting_team(team_of(rally.serve.server), place.shot)
    return hitter if place.reason == "double_bounce" else other_team(hitter)


def _search(
    rally: Rally, window: list[Candidate], scene: Scene, w: Weights
) -> tuple[_Place, _Way, dict[_Place, _Way]]:
    """The place the best way ends in, that way, and every place with its ways."""
    ways: dict[_Place, _Way] = {}
    ways_round = _ways_round(scene)
    for a_half in ways_round:
        even = -math.log(len(ways_round))
        before = _Place("before", 0, rally.start_frame - 1, rally.start_t, a_half, True)
        ways[before] = _Way(even, even, None)
        missed = _Place("air", 1, rally.start_frame, rally.start_t, a_half, False)
        cost = even + math.log(1 - w.serve_seen)
        ways[missed] = _Way(cost, cost, _Step("hit", rally.start_frame, None, None))

    for c in window:
        after: dict[_Place, _Way] = {}
        floor = _floor(c, scene)
        for place, way in ways.items():
            _add(after, place, way.best + _pass(place, c, w), way.total + _pass(place, c, w), way)
            for move in _moves(place, c, floor, rally, scene, w):
                last = _steps(way.last, place, move, c)
                if last is not None:
                    _add(after, move.to, way.best + move.cost, way.total + move.cost, last)
        best = max(way.best for way in after.values())
        ways = {place: way for place, way in after.items() if way.best > best - PRUNE}

    done: dict[_Place, _Way] = {}
    for place, way in ways.items():
        if place.phase == "before":
            continue  # nothing was the serve, and the way that adds it covers that
        cost = 0.0 if place.phase in ("net", "dead") else math.log(w.stops_in_play)
        at = replace(place, reason="net") if place.phase == "net" else place
        _add(done, at, way.best + cost, way.total + cost, way)
    end = max(done, key=lambda p: done[p].best)
    return end, done[end], done


def _ways_round(scene: Scene) -> list[Half | None]:
    """Team A's half, or both when only a camera is there to judge the bounces."""
    if scene.halves is not None:
        return [scene.halves["A"]]
    return [None] if scene.view.camera is None else ["near", "far"]


def _add(
    ways: dict[_Place, _Way], place: _Place, best: float, total: float, last: _Way | _Step
) -> None:
    step = last.last if isinstance(last, _Way) else last
    found = ways.get(place)
    if found is None:
        ways[place] = _Way(best, total, step)
        return
    high, low = max(found.total, total), min(found.total, total)
    found.total = high + math.log1p(math.exp(low - high))
    if best > found.best:
        found.best, found.last = best, step


def _pass(place: _Place, c: Candidate, w: Weights) -> float:
    """The cost of passing over a candidate."""
    nothing = 1 - c.conf
    quiet = place.phase in ("before", "net", "dead")
    return math.log(max(nothing, w.dead_keep if quiet else w.wrong_nothing))


def _steps(last: _Step | None, place: _Place, move: _Move, c: Candidate) -> _Step | None:
    """The way with the move's events, the added ones spread evenly up to the candidate. None
    when there aren't enough frames between."""
    count = len(move.kinds)
    frames = [place.frame + (c.frame - place.frame) * n // count for n in range(1, count + 1)]
    if any(b <= a for a, b in zip([place.frame, *frames], frames, strict=False)):
        return None
    for kind, frame in zip(move.kinds, frames, strict=True):
        last = _Step(kind, frame, c if frame == c.frame else None, last)
    return last


def _next(shot: int) -> int:
    return shot + 1 if shot < 4 else 3


def _moves(
    place: _Place,
    c: Candidate,
    floor: tuple[float, float] | None,
    rally: Rally,
    scene: Scene,
    w: Weights,
) -> Iterator[_Move]:
    """Every way to take the candidate as an event from this place."""
    if place.phase == "dead":
        return
    now = replace(place, frame=c.frame, t=c.t)
    if place.phase == "before":
        if c.p_hit >= w.least:
            late = (c.t - rally.start_t) / w.serve_late_s
            cost = _take(c.p_hit, w) + _by(c, rally, 1, w) + math.log(w.serve_seen) - late
            yield _Move(replace(now, phase="air", shot=1), cost, ("hit",))
        return

    added_serve = not place.served and place.shot == 1 and place.phase == "air"
    gap = math.inf if added_serve else c.t - place.t
    if c.p_hit >= w.least:
        for before, shot, cost in _before_hit(place, gap, w):
            hit = _take(c.p_hit, w) + _by(c, rally, _next(shot), w)
            to = replace(now, phase="air", shot=_next(shot))
            yield _Move(to, cost + hit, (*before, "hit"))
    for before, shot, cost in _before_landing(place, gap, w):
        if c.p_net >= w.least:
            to = replace(now, phase="net", shot=shot)
            yield _Move(to, cost + _take(c.p_net, w), (*before, "net"))
        if c.p_bounce >= w.least:
            touch = None
            if floor is None and not before and not added_serve:
                touch = _touch(place, c, rally, scene)
            for phase, reason, landing in _landings(shot, place.a_half, floor, touch, rally, w):
                to = replace(now, phase=phase, shot=shot, reason=reason)
                bounce = cost + _take(c.p_bounce, w) + landing
                yield _Move(to, bounce, (*before, "bounce"))
    if c.p_bounce >= w.least:
        yield from _second(place, now, c, floor, rally, w)


def _second(
    place: _Place,
    now: _Place,
    c: Candidate,
    floor: tuple[float, float] | None,
    rally: Rally,
    w: Weights,
) -> Iterator[_Move]:
    """A bounce after the net or after a first bounce."""
    if place.phase == "net":
        over = math.log(w.net_cord) + _take(c.p_bounce, w)
        for phase, reason, landing in _landings(place.shot, place.a_half, floor, None, rally, w):
            if reason != "unreturned":  # on the hitter's half the net had already ended it
                to = replace(now, phase=phase, reason=reason)
                yield _Move(to, over + landing, ("bounce",))
    elif place.phase in ("in", "unplaced"):
        cost = _take(c.p_bounce, w) + math.log(w.second_bounce)
        cost += math.log(_over(place.shot, place.a_half, floor, rally, w))
        reason = "double_bounce" if place.phase == "in" else None
        yield _Move(replace(now, phase="dead", reason=reason), cost, ("bounce",))


def _take(p: float, w: Weights) -> float:
    """The score of taking a candidate as a kind it has probability `p` for."""
    return math.log(p) + math.log((1 - w.accept) / w.accept)


def _by(c: Candidate, rally: Rally, shot: int, w: Weights) -> float:
    """What the wrists say about the team of `shot` having hit, against either team."""
    if c.hitter is None or sum(c.hitter) <= 0:
        return 0.0
    team = _hitting_team(team_of(rally.serve.server), shot)
    share = sum(p for p, name in zip(c.hitter, PLAYER_IDS, strict=True) if team_of(name) == team)
    return math.log(2 * max(share / sum(c.hitter), w.wrong_wrist))


Before = tuple[tuple[Kind, ...], int, float]
"""Events to add before the candidate, the last shot after them, and their cost."""


def _before_hit(place: _Place, gap: float, w: Weights) -> Iterator[Before]:
    """What can stand between the last event and a hit."""
    if place.phase in ("in", "unplaced"):
        yield (), place.shot, 0.0
    elif gap >= w.shot_gap_s:
        early = place.shot <= 2
        cost = math.log(w.volleyed_early if early else w.volley)
        yield (), place.shot, cost + (math.log(w.net_cord) if place.phase == "net" else 0.0)
        if early and place.phase == "air" and gap >= w.bounce_gap_s:
            yield ("bounce",), place.shot, math.log(w.missed_bounce)
    for before, shot, cost in _missed(place, gap, w):
        if shot <= 2:
            yield (*before, "bounce"), shot, cost + math.log(w.missed_bounce)
        else:
            yield before, shot, cost + math.log(w.volley)


def _before_landing(place: _Place, gap: float, w: Weights) -> Iterator[Before]:
    """What can stand between the last event and a shot's first bounce or its net touch."""
    if place.phase == "air":
        yield (), place.shot, 0.0
    yield from _missed(place, gap, w)


def _missed(place: _Place, gap: float, w: Weights) -> Iterator[Before]:
    """One hit the spotter missed, with the bounce it needs before it."""
    if place.phase == "net" or gap < 2 * w.shot_gap_s:
        return
    cost = math.log(w.missed_hit)
    if place.phase != "air":
        yield ("hit",), _next(place.shot), cost
    elif place.shot <= 2:
        yield ("bounce", "hit"), _next(place.shot), cost + math.log(w.missed_bounce)
    else:
        yield ("hit",), _next(place.shot), cost + math.log(w.volley)


def _touch(place: _Place, c: Candidate, rally: Rally, scene: Scene) -> Touch | None:
    """What the ball's flight since the last hit says of a touch with no place on the floor."""
    if scene.flights is None or place.a_half is None:
        return None
    a_hit = _hitting_team(team_of(rally.serve.server), place.shot) == "A"
    half = place.a_half if a_hit else other_half(place.a_half)
    return scene.flights.touch(place.frame, c.frame, half, _box(half == "near", place.shot, rally))


def _landings(
    shot: int,
    a_half: Half | None,
    floor: tuple[float, float] | None,
    touch: Touch | None,
    rally: Rally,
    w: Weights,
) -> Iterator[tuple[Phase, EndReason | None, float]]:
    """What a shot's first bounce can mean, and the score of each. `touch` is what the flight says
    when there is no floor point."""
    if touch is not None:
        own, outside, inside = (
            max(w.wrong_floor, p) for p in (touch.own, touch.outside, touch.inside)
        )
        crossed = math.log(1 - w.unreturned)
        yield "unplaced", None, crossed + math.log((1 - w.out) * inside)
        yield "dead", "out", crossed + math.log(w.out * outside)
        yield "dead", "unreturned", math.log(w.unreturned * own)
        return
    if floor is None or a_half is None:
        yield "unplaced", None, 0.0
        return
    over = _over(shot, a_half, floor, rally, w)
    crossed = math.log((1 - w.unreturned) * over)
    outside = _outside(floor, shot, rally)
    p_out = _soft(outside / w.line_blur_ft, w)
    yield "in", None, crossed + math.log((1 - w.out) * (1 - p_out))
    yield "dead", "out", crossed + math.log(w.out * p_out)
    yield "dead", "unreturned", math.log(w.unreturned * (1 - over))


def _over(
    shot: int, a_half: Half | None, floor: tuple[float, float] | None, rally: Rally, w: Weights
) -> float:
    """How likely a floor point is on the half of the team that didn't hit."""
    if floor is None or a_half is None:
        return 1.0
    a_hit = _hitting_team(team_of(rally.serve.server), shot) == "A"
    target = other_half(a_half) if a_hit else a_half
    past = NET_Y - floor[1] if target == "far" else floor[1] - NET_Y
    return _soft(past / w.net_blur_ft, w)


def _soft(z: float, w: Weights) -> float:
    """The normal distribution's share below `z`, kept `w.wrong_floor` away from 0 and 1."""
    return min(1 - w.wrong_floor, max(w.wrong_floor, 0.5 * (1 + math.erf(z / math.sqrt(2)))))


def _outside(floor: tuple[float, float], shot: int, rally: Rally) -> float:
    """Feet from a bounce to the lines that decide it, negative inside them. For the serve they
    are the service court's. For a later shot they are the outer ones, because the net decides
    the rest."""
    x, y = floor
    x0, x1, y0, y1 = _box(y < NET_Y, shot, rally)
    dx, dy = max(x0 - x, x - x1), max(y0 - y, y - y1)
    return math.hypot(dx, dy) if min(dx, dy) > 0 else max(dx, dy)


def _box(far: bool, shot: int, rally: Rally) -> Box:
    """The lines a shot must land in, as x0, x1, y0, y1. `far` is the half a serve lands on."""
    return _service_court(far, rally) if shot == 1 else (0.0, WIDTH, 0.0, LENGTH)


def _service_court(far: bool, rally: Rally) -> Box:
    """The box a serve must land in on this half, as x0, x1, y0, y1."""
    y0, y1 = (0.0, FAR_KITCHEN_Y) if far else (NEAR_KITCHEN_Y, LENGTH)
    left = in_service_court((CENTRE_X / 2, (y0 + y1) / 2), rally.serve.side)
    return (0.0, CENTRE_X, y0, y1) if left else (CENTRE_X, WIDTH, y0, y1)


def _events(rally: Rally, last: _Step | None, scene: Scene) -> list[Event]:
    """The events of a way, in time order."""
    steps: list[_Step] = []
    while last is not None:
        steps.append(last)
        last = last.before
    serving = team_of(rally.serve.server)
    state = _State("net", 0, 0)
    events: list[Event] = []
    for step in reversed(steps):
        c, t = step.c, float(scene.times[step.frame])
        if step.kind == "hit":
            shot = state.shot + 1
            player, conf = None, INSERTED_CONF
            if c is not None:
                player, share = _hitter(c, _hitting_team(serving, shot), scene)
                conf = c.p_hit * share
            if shot == 1 and scene.players:
                player, conf = rally.serve.server, INSERTED_CONF if c is None else c.p_hit
            elif shot == 1 and c is not None:
                conf = c.p_hit * NO_HITTER
            volley = shot > 1 and state.bounces == 0
            fields = _hit(step.frame, t, player, shot, volley, conf)
            state = _State("hit", shot, 0)
        elif step.kind == "bounce":
            if c is None:
                fields = _bounce(step.frame, t, None, False, INSERTED_CONF)
            else:
                fields = _bounce(step.frame, t, c.xy, _close(c, state, scene), c.p_bounce)
            state = _State("bounce", state.shot, state.bounces + 1)
        else:
            conf = INSERTED_CONF if c is None else c.p_net
            fields = {"type": "net", "frame": step.frame, "t": t, "conf": conf}
            state = _State("net", state.shot, state.bounces)
        events.append(_event(rally, len(events) + 1, fields))
    return events
