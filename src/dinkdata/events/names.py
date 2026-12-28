"""Which player of a run is which player of the labels (DESIGN 6.7).

A run names the players on its own, so its p1 can be the labels' p3, and training would learn that
the wrong player hit the ball. At each labelled hit, the player of the run whose wrist is nearest
the ball is most often the hitter. So the names are matched by the hits, one game of the labels at
a time: the best pairing agrees with the most hits.

The servers in the run's events.json aren't used. A serve formation can name the server's partner
at most serves of a game, when both stand on one side of the centre line (K24), while
players.parquet, which the spotter reads, has the names right.

Partners stay partners, as p1 and p2 are one team in both namings. When several pairings are equally
good, only the players they all agree on are matched, because a wrong match teaches a wrong hitter.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations

from dinkdata.contracts.common import PlayerId, team_of
from dinkdata.events.wrists import PLAYER_IDS

_PAIRINGS: list[dict[PlayerId, PlayerId]] = [
    dict(zip(PLAYER_IDS, order, strict=True))
    for order in permutations(PLAYER_IDS)
    if team_of(order[0]) == team_of(order[1])
]
"""Every way to give the labels' players a run id that keeps partners together."""


@dataclass(frozen=True)
class Names:
    run_id: dict[PlayerId, PlayerId]
    """The run's id of each player of the labels who is matched."""
    agree: int
    """The hits that agree with the match."""
    hits: int
    """The hits the match was made from: those with the ball and a wrist in view."""


def match_names(hits: Sequence[tuple[PlayerId, PlayerId]]) -> Names:
    """Match the players from the hits of one game. Each hit is the labels' hitter and the run's
    player nearest the ball."""
    agree = [sum(p[label] == near for label, near in hits) for p in _PAIRINGS]
    best = [p for p, count in zip(_PAIRINGS, agree, strict=True) if count == max(agree)]
    sure: dict[PlayerId, PlayerId] = {
        label: run_id
        for label, run_id in best[0].items()
        if all(pairing[label] == run_id for pairing in best)
    }
    return Names(sure, max(agree), len(hits))
