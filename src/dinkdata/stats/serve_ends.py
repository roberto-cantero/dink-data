"""Which team gets serve stats in a game, by the camera's framing and the end the team serves from
(docs/STATS.md, "Serve stats by framing and end").

A serve stat is only worth showing when the pipeline tells the server from their partner. That
depends on the camera's framing (`dinkdata.court.framing`) and on whether the serving team stands
near the camera or far from it. `SERVE_STATS_SHIP` lists the pairs that reach the 95%
partner-identity target. A team that serves from any other end in a game gets no serve stats for
that game, and the other team keeps theirs.

The rule reads the framing, where the teams stand and who serves, never who won, so leaving a
team's serve stats out doesn't show the winner (ADR 0019).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import get_args

from dinkdata.contracts.common import Team, team_of
from dinkdata.contracts.game_log import Rally
from dinkdata.court.framing import Framing
from dinkdata.court.zones import Half

SERVE_STATS_SHIP: frozenset[tuple[Framing, Half]] = frozenset(
    {
        ("all_corners", "near"),
        ("all_corners", "far"),
        ("corners_cut", "near"),
    }
)
"""The framing and end pairs whose serve stats ship. From dev (K7): with the corners cut, the far
server is named right at 118 of 126 serves (93.7%), and the other three pairs pass. The M2 test
read (#224) checks each pair against the same 95% and sets the final list."""


@dataclass(frozen=True)
class ServeView:
    """What the serve rule knows about a recording besides its game log."""

    framing: Framing
    halves: Mapping[str, Mapping[Team, Half]]
    """Each team's half by rally id. A rally whose halves weren't seen has no entry."""


def teams_without_serve_stats(rallies: Sequence[Rally], view: ServeView) -> frozenset[Team]:
    """The teams of one game that serve from an end that doesn't ship on this framing.

    One serve from a failing end is enough. A team whose end wasn't seen at any of its serves
    could be at either, so both ends must ship.
    """
    passing = {end for framing, end in SERVE_STATS_SHIP if framing == view.framing}
    out: set[Team] = set()
    for team in get_args(Team):
        serves = [r for r in rallies if team_of(r.serve.server) == team]
        ends = {view.halves[r.id][team] for r in serves if r.id in view.halves}
        if serves and not (ends or set(get_args(Half))) <= passing:
            out.add(team)
    return frozenset(out)
