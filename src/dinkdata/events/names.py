"""Which player of a run is which player of the labels (DESIGN 6.7).

A run names the players on its own, so its p1 can be the labels' p3, and training would learn that
the wrong player hit the ball. The names are matched by who serves, one game of the labels at a
time, as eval does (`dinkdata.eval.partners.pair_ids`): the best pairing agrees with the most serves
whose server the run names.

Two things are stricter than in eval, because about 14 rallies are labelled in a game and a wrong
match teaches a wrong hitter. Partners stay partners, as p1 and p2 are one team in both namings. And
when several pairings are equally good, only the players they all agree on are matched.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations

from dinkdata.contracts.common import PlayerId, team_of
from dinkdata.contracts.game_log import Rally
from dinkdata.eval.match import MAX_SERVE_GAP_S, match_starts
from dinkdata.events.wrists import PLAYER_IDS
from dinkdata.players.unknown import KNOWN_CONF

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
    """The serves that agree with the match."""
    serves: int
    """The serves the match was made from: those whose server the run names."""


def match_names(labelled: Sequence[Rally], run: Sequence[Rally]) -> Names:
    """Match the players of `labelled`, the rallies of one game, to those of the run's rallies."""
    servers: list[tuple[PlayerId, PlayerId]] = [
        (label.serve.server, found.serve.server)
        for label, found in match_starts(labelled, run, MAX_SERVE_GAP_S)
        if found.serve.conf >= KNOWN_CONF
    ]
    agree = [sum(p[label] == found for label, found in servers) for p in _PAIRINGS]
    best = [p for p, count in zip(_PAIRINGS, agree, strict=True) if count == max(agree)]
    sure: dict[PlayerId, PlayerId] = {
        label: run_id
        for label, run_id in best[0].items()
        if all(pairing[label] == run_id for pairing in best)
    }
    return Names(sure, max(agree), len(servers))
