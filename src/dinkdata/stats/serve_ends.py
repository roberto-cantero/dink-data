"""Which team gets serve stats in a game, by the camera's framing and the end the team plays from
(docs/STATS.md, "Serve stats by framing and end").

A serve stat is only worth showing when the pipeline tells the server from their partner. That
depends on the camera's framing (`dinkdata.court.framing`) and on whether the serving team stands
near the camera or far from it. `SERVE_STATS_SHIP` lists the pairs that reach the 95%
partner-identity target. A team that plays from any other end in a game gets no serve stats for
that game, and the other team keeps theirs.

The rule reads only the framing and where the teams stand, never who served or won, so leaving a
team's serve stats out doesn't show the winner (ADR 0019).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import get_args

from dinkdata.contracts.common import Team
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
    """The teams of one game that play from an end that doesn't ship on this framing.

    A team's ends come from every rally, not only those it serves. Which rallies a team serves
    depends on which it won, so reading only those could show who won (ADR 0019). One rally at a
    failing end is enough. Without any rally that shows the ends, a team could be at either, so
    both must ship.
    """
    passing = {end for framing, end in SERVE_STATS_SHIP if framing == view.framing}
    seen = [view.halves[r.id] for r in rallies if r.id in view.halves]
    both = set(get_args(Half))
    return frozenset(
        team for team in get_args(Team) if not ({h[team] for h in seen} or both) <= passing
    )
