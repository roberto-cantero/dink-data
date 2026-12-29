"""Rally grammar decoder v0: a greedy rule decoder inside each rally (DESIGN 6.8).

It walks the rally's candidates in time order and takes each one whose probability, for a kind
the grammar allows next, passes MIN_P. The serve is a hit near the rally's start by the known
server. The serve and the return must bounce before the next hit, so a hit there brings a
low-confidence bounce with it. Later hits may be volleys. A second bounce, or a bounce on the
hitter's own half, ends the rally. M3 replaces this with Viterbi behind the same `Decoder`.

The end reason comes from what follows the last hit (docs/LABELLING.md, End reasons), and no
event after the one that decides it is kept. The rally keeps the rallies stage's end, because v0
guesses the deciding event badly (DESIGN 6.8, #214). Every event stays inside the rally.

The rally's `conf` is the confidence in its boundaries and winner, and v0 keeps the rallies
stage's value. Each event keeps its own `conf`, and a stat item takes the lowest of the rally's
and the events it used (docs/STATS.md). From M3 the decoder lowers the rally's `conf` only when
the ball's winner and the next-serve winner disagree (DESIGN 6.8, #187 decision 5). v0 decides
no winner from the ball, so it never lowers it.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from dinkdata.contracts.common import PlayerId, Team, team_of
from dinkdata.contracts.events import Bounce, EndReason, Event, Hit, Net
from dinkdata.contracts.game_log import Rally
from dinkdata.court.zones import (
    CENTRE_X,
    FAR_KITCHEN_Y,
    LENGTH,
    NEAR_KITCHEN_Y,
    WIDTH,
    Half,
    half,
    in_court,
    in_service_court,
)
from dinkdata.events.candidate import Candidate
from dinkdata.events.view import CourtView
from dinkdata.events.wrists import PLAYER_IDS
from dinkdata.stats.compute import other_team
from dinkdata.stats.shots import team_half

MIN_P = 0.25
"""A candidate becomes an event when its probability for an allowed kind passes this."""
SERVE_WINDOW_S = 3.0
"""The serve is looked for this long after the rally's start: the serve detector puts 70% of
serves within 3 s (K6)."""
SECOND_BOUNCE = 0.5
"""A second bounce ends the rally, so it needs twice the evidence a hit does."""
INSERTED_CONF = 0.1
"""The `conf` of an event the grammar needs but no candidate showed."""
NO_HITTER = 0.4
"""A hit whose hitter is unknown keeps this share of its probability as `conf`. A known hitter
keeps at least 0.5, when both players of the team are as near."""
CLOSE_BALLS = 1.0
"""A bounce within this many ball widths of a line that decides it is a close call."""

Kind = Literal["hit", "bounce", "net"]


@dataclass(frozen=True)
class Scene:
    """What a rally's decoder knows besides the candidates."""

    view: CourtView
    times: np.ndarray
    """Each frame's `t`, by frame index."""
    halves: dict[Team, Half] | None
    """Each team's half from the players' feet. None without players.parquet or a camera."""
    players: bool
    """Whether players.parquet was read, so a hit can name its hitter."""


class Decoder(Protocol):
    def __call__(self, rally: Rally, candidates: Sequence[Candidate], scene: Scene) -> Rally: ...


@dataclass
class _State:
    last: Kind
    shot: int
    bounces: int


def decode_greedy(rally: Rally, candidates: Sequence[Candidate], scene: Scene) -> Rally:
    """The rally with its events and end reason from the candidates. Its start and end stay."""
    window = [c for c in candidates if rally.start_frame <= c.frame <= rally.end_frame]
    serving = team_of(rally.serve.server)
    events: list[Event] = []

    def add(event: dict) -> None:
        events.append(_event(rally, len(events) + 1, event))

    serve = next(
        (c for c in window if c.t <= rally.start_t + SERVE_WINDOW_S and c.p_hit >= MIN_P),
        None,
    )
    server: PlayerId | None = rally.serve.server if scene.players else None
    if serve is None:
        add(_hit(rally.start_frame, rally.start_t, server, 1, False, INSERTED_CONF))
        rest = window
    else:
        conf = serve.p_hit * (1.0 if scene.players else NO_HITTER)
        add(_hit(serve.frame, serve.t, server, 1, False, conf))
        rest = [c for c in window if c.frame > serve.frame]

    state = _State("hit", 1, 0)
    for c in rest:
        if c.frame <= events[-1].frame:
            continue
        options = _options(state, c)
        if state.last == "hit" and state.shot <= 2 and max(c.p_bounce, c.p_net) >= MIN_P:
            # The serve and return must bounce, so a candidate that reads as that bounce is
            # taken as it before a hit that would need a bounce inserted.
            del options["hit"]
        if not options:
            continue
        kind, p = max(options.items(), key=lambda item: item[1])
        if p < MIN_P:
            continue
        if kind == "hit":
            if state.shot <= 2 and state.bounces == 0:
                frame = (events[-1].frame + c.frame) // 2
                if events[-1].frame < frame < c.frame:
                    add(_bounce(frame, float(scene.times[frame]), None, False, INSERTED_CONF))
                    state.bounces = 1
            team = _hitting_team(serving, state.shot + 1)
            player, share = _hitter(c, team, scene)
            volley = state.bounces == 0
            add(_hit(c.frame, c.t, player, state.shot + 1, volley, p * share))
            state = _State("hit", state.shot + 1, 0)
        elif kind == "bounce":
            add(_bounce(c.frame, c.t, c.xy, _close(c, state, scene), p))
            state = _State("bounce", state.shot, state.bounces + 1)
            if state.bounces == 2 or _own_half(c, state, serving, scene):
                break
        else:
            add({"type": "net", "frame": c.frame, "t": c.t, "conf": p})
            state = _State("net", state.shot, state.bounces)

    placed = _place(rally, events, scene)
    reason, deciding = _end(placed, scene)
    if deciding is not None:
        # The one place to move the rally's end to `deciding`, once a dev table shows that its
        # end is better than the rallies stage's (#214). The stage reads back its own
        # events.json, so a second run would then decode inside the moved end.
        kept = [e for e in placed.events if e.frame <= deciding.frame]
        placed = placed.model_copy(update={"events": kept})
    return Rally.model_validate(
        placed.model_copy(update={"end_reason": reason}).model_dump(by_alias=True)
    )


def _options(state: _State, c: Candidate) -> dict[Kind, float]:
    """What the grammar allows next, and the candidate's probability for each."""
    if state.last == "hit":
        return {"bounce": c.p_bounce, "net": c.p_net, "hit": c.p_hit}
    if state.last == "bounce":
        return {"hit": c.p_hit, "bounce": c.p_bounce * SECOND_BOUNCE}
    return {"bounce": c.p_bounce, "hit": c.p_hit}


def _hitting_team(serving: Team, shot: int) -> Team:
    """The serving team hits the odd shots and the receiving team the even ones."""
    return serving if shot % 2 == 1 else other_team(serving)


def _hitter(c: Candidate, team: Team, scene: Scene) -> tuple[PlayerId | None, float]:
    """The player of `team` whose wrist is nearest, and the share of `conf` the hit keeps."""
    if not scene.players or c.hitter is None:
        return None, NO_HITTER
    pair = [i for i, p in enumerate(PLAYER_IDS) if team_of(p) == team]
    total = sum(c.hitter[i] for i in pair)
    if total <= 0:
        return None, NO_HITTER
    best = max(pair, key=lambda i: c.hitter[i])  # type: ignore[index]
    return PLAYER_IDS[best], c.hitter[best] / total


def _hit(
    frame: int, t: float, player: PlayerId | None, shot: int, volley: bool, conf: float
) -> dict:
    return {
        "type": "hit",
        "frame": frame,
        "t": t,
        "player": player,
        "shot_index": shot,
        "volley": volley,
        "conf": conf,
    }


def _bounce(frame: int, t: float, xy: tuple[float, float] | None, close: bool, conf: float) -> dict:
    return {
        "type": "bounce",
        "frame": frame,
        "t": t,
        "image_xy": xy,
        "court_xy": None,
        "in": None,
        "close_call": close,
        "conf": conf,
    }


def _event(rally: Rally, n: int, fields: dict) -> Event:
    fields = {"id": f"{rally.id}_e{n}"} | fields
    kinds: dict[str, type[Event]] = {"hit": Hit, "bounce": Bounce, "net": Net}  # type: ignore[dict-item]
    return kinds[fields["type"]].model_validate(fields)  # type: ignore[union-attr]


def _floor(c: Candidate, scene: Scene) -> tuple[float, float] | None:
    if c.xy is None:
        return None
    x, y = scene.view.to_court(np.array(c.xy))[0]
    return (float(x), float(y)) if np.isfinite([x, y]).all() else None


def _own_half(c: Candidate, state: _State, serving: Team, scene: Scene) -> bool:
    """Whether a first bounce landed on the hitter's own half, which ends the rally."""
    point = _floor(c, scene)
    if state.bounces != 1 or point is None or scene.halves is None:
        return False
    return half(point) == scene.halves[_hitting_team(serving, state.shot)]


def _close(c: Candidate, state: _State, scene: Scene) -> bool:
    """Whether a bounce is within CLOSE_BALLS ball widths of a line that decides it: the
    service court's lines for the serve, the outer lines for later shots."""
    point = _floor(c, scene)
    if point is None or c.xy is None:
        return False
    x, y = point
    lines = [abs(x), abs(x - WIDTH), abs(y), abs(y - LENGTH)]
    if state.shot == 1 and state.bounces == 0:
        lines += [abs(x - CENTRE_X), abs(y - FAR_KITCHEN_Y), abs(y - NEAR_KITCHEN_Y)]
    width = scene.view.ball_width(np.array(c.xy))[0] * scene.view.feet_per_pixel(np.array(point))[0]
    return bool(np.isfinite(width) and min(lines) <= CLOSE_BALLS * width)


def _place(rally: Rally, events: list[Event], scene: Scene) -> Rally:
    """The rally with its events and each seen bounce's floor point."""
    placed: list[Event] = []
    for e in events:
        if isinstance(e, Bounce) and e.image_xy is not None:
            x, y = scene.view.to_court(np.array(e.image_xy))[0]
            if np.isfinite([x, y]).all():
                e = e.model_copy(update={"court_xy": (float(x), float(y))})
        placed.append(e)
    return rally.model_copy(update={"events": placed})


def _end(rally: Rally, scene: Scene) -> tuple[EndReason | None, Event | None]:
    """The end reason from what follows the last hit, and the event that decides it.

    A net touch ends the rally unless the ball then lands on the other half, and a bounce after
    it on an unknown half gives null. A first bounce on
    the hitter's half is `unreturned`, outside the court or the service court `out`, and a
    second bounce `double_bounce`. Without each team's half none of these can be told, and a
    ball that is lost after the last hit says nothing. Both give null."""
    hits = [e for e in rally.events if isinstance(e, Hit)]
    last = hits[-1]
    after = rally.events[rally.events.index(last) + 1 :]
    if not after:
        return None, None
    hitter = _hitting_team(team_of(rally.serve.server), last.shot_index)
    halves = scene.halves or _seen_halves(rally)
    bounces = [e for e in after if isinstance(e, Bounce)]
    first = after[0]
    if isinstance(first, Net):
        landed = bounces[0] if bounces else None
        if landed is None:
            return "net", first
        if landed.court_xy is None or halves is None:
            return None, None  # it may have gone over, and the picture can't say
        if half(landed.court_xy) != halves[other_team(hitter)]:
            return "net", first
        first = landed  # a net cord that went over: the bounce decides
    if not isinstance(first, Bounce) or first.court_xy is None or halves is None:
        return None, None
    point = first.court_xy
    if half(point) == halves[hitter]:
        return "unreturned", first
    landed_in = (
        in_service_court(point, rally.serve.side) if last.shot_index == 1 else in_court(point)
    )
    if not landed_in:
        return "out", first
    second = next((b for b in bounces if b.frame > first.frame), None)
    if second is not None:
        return "double_bounce", second
    return None, None


def _seen_halves(rally: Rally) -> dict[Team, Half] | None:
    """Each team's half from where the serve or the return landed, as the stats read it."""
    a, b = team_half(rally, "A"), team_half(rally, "B")
    return None if a is None or b is None else {"A": a, "B": b}
