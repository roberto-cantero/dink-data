"""What a rally's decoder gets, and the events it makes (DESIGN 6.8).

`Decoder` turns a rally's candidates into its events, and `Scene` is what it knows besides them.
`viterbi` is the one decoder. The functions here turn its choices into events: who hit the ball,
where a bounce landed, and whether it is a close call.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from dinkdata.contracts.common import PlayerId, Team, team_of
from dinkdata.contracts.events import Bounce, Event, Hit, Net
from dinkdata.contracts.game_log import Rally
from dinkdata.court.zones import (
    CENTRE_X,
    FAR_KITCHEN_Y,
    LENGTH,
    NEAR_KITCHEN_Y,
    WIDTH,
    Half,
)
from dinkdata.events.candidate import Candidate
from dinkdata.events.view import CourtView
from dinkdata.events.wrists import PLAYER_IDS
from dinkdata.stats.compute import other_team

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
