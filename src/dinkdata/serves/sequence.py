"""The serve sequence: games from detected serves, and each rally's winner (DESIGN 6.9).

Games. Teams switch ends between games, so a game ends where team A's half changes and stays
changed. A single serve on the wrong end is an identity slip, not a new game. A long break in
serving also ends a game.

Winners. Each rally's winner comes from the next serve, through the side-out replay in
`dinkdata.serves.replay` with no labelled winners. The other team serving next, or the same
server again, settles the rally. When the partner serves next, the replay's rules say who won
if they can, and that answer gets a low confidence, because a team that won and forgot to swap
looks the same. When the same team serves next and either serve's server is unknown, the serves
can't show whether the same server or the partner served, so the rally is unsettled too and
gets the same low confidence. A game's last rally has no next serve, so its winner is unknown.
The replay's score stays in memory and goes into no file (ADR 0019).

A rally can also be found from play alone, with nothing that shows which team served (#340). Its
serve then holds only a best guess. So it names no winner for its own rally or for the one before
it, it never shows an end switch, and the replay starts again after it.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby, islice
from typing import TypeVar

from dinkdata.contracts.common import PlayerId, Side, Team, team_of
from dinkdata.contracts.events import WinnerSource
from dinkdata.court.zones import Half, other_half
from dinkdata.serves.replay import ServeMark, replay_game

GAME_BREAK_S = 180.0
"""A gap between serves this long or longer ends a game even without an end switch."""
SWITCH_SERVES = 2
"""Serves in a row on the new end that it takes to call an end switch."""
SETTLED_CONF = 0.9
"""Confidence of a winner the next serve settles: the other team or the same server serves."""
RULES_CONF = 0.5
"""Confidence of a winner only the rules give: the partner serves next, or the same team serves
next and a server is unknown."""


@dataclass(frozen=True)
class SeenServe:
    t: float
    server: PlayerId
    side: Side
    half: Half
    """The half the serving team stands in."""

    @property
    def server_known(self) -> bool:
        """Whether the pipeline names the server. A serve without a confidence is known."""
        return True

    @property
    def team_known(self) -> bool:
        """Whether the pipeline knows which team serves."""
        return True

    @property
    def team_a_half(self) -> Half:
        return self.half if team_of(self.server) == "A" else other_half(self.half)


S = TypeVar("S", bound=SeenServe)


@dataclass(frozen=True)
class Winner:
    team: Team | None
    source: WinnerSource | None
    conf: float


def split_games(serves: Sequence[S]) -> list[list[S]]:
    """Time-ordered serves cut into games."""
    games: list[list[S]] = []
    current: list[S] = []
    end: Half | None = None
    for i, serve in enumerate(serves):
        if current:
            switched = False
            if end is not None and serve.team_known:
                ahead = list(islice((s for s in serves[i:] if s.team_known), SWITCH_SERVES))
                switched = len(ahead) == SWITCH_SERVES and all(s.team_a_half != end for s in ahead)
            if switched or serve.t - current[-1].t >= GAME_BREAK_S:
                games.append(current)
                current, end = [], None
        current.append(serve)
        if end is None and serve.team_known:
            end = serve.team_a_half
    if current:
        games.append(current)
    return games


def next_serve_settles(server: PlayerId, after: PlayerId, *, servers_known: bool) -> bool:
    """Whether a serve by `after` shows who won the rally that `server` served: the other team
    serves, or the same server does and both servers are known."""
    if team_of(after) != team_of(server):
        return True
    return servers_known and after == server


def rally_winners(serves: Sequence[SeenServe]) -> list[Winner]:
    """The winner of each serve's rally in one game, in order."""
    winners: list[Winner] = []
    for known, some in groupby(serves, key=lambda s: s.team_known):
        block = list(some)
        winners += _winners(block) if known else [Winner(None, None, 0.0)] * len(block)
    return winners


def _winners(serves: Sequence[SeenServe]) -> list[Winner]:
    """The winner of each rally in a stretch of serves whose teams are all known. The last one has
    no next serve to tell it."""
    replayed = replay_game(
        [ServeMark(t=s.t, server=s.server, side=s.side) for s in serves], finished=False
    )
    winners: list[Winner] = []
    for i, rally in enumerate(replayed.rallies):
        if rally.winner_team is None or i + 1 == len(serves):
            winners.append(Winner(None, None, 0.0))
            continue
        here, after = serves[i], serves[i + 1]
        known = here.server_known and after.server_known
        settled = next_serve_settles(here.server, after.server, servers_known=known)
        winners.append(
            Winner(rally.winner_team, "next_serve", SETTLED_CONF if settled else RULES_CONF)
        )
    return winners
