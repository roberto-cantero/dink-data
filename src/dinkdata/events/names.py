"""Which player of a run is which player of the labels (DESIGN 6.7).

A run names the players on its own, so its p1 can be the labels' p3, and training would learn that
the wrong player hit the ball. The names are matched by who serves, with the pairing that eval
uses (`dinkdata.eval.partners.pair_ids`), one game of the labels at a time.

About 14 rallies are labelled in a game, and a run gets some servers wrong. So a player counts as
matched only when more serves agree with the match than not. Once three are matched, the fourth is
too.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from dinkdata.contracts.common import PlayerId
from dinkdata.contracts.game_log import Rally
from dinkdata.eval.match import MAX_SERVE_GAP_S, match_starts
from dinkdata.eval.partners import pair_ids
from dinkdata.players.unknown import KNOWN_CONF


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
    pairs = match_starts(labelled, run, MAX_SERVE_GAP_S)
    label_id = pair_ids(pairs)
    votes: dict[PlayerId, int] = dict.fromkeys(label_id, 0)
    agree = serves = 0
    for label, found in pairs:
        if found.serve.conf < KNOWN_CONF:
            continue
        right = label_id[found.serve.server] == label.serve.server
        votes[found.serve.server] += 1 if right else -1
        agree += right
        serves += 1
    sure: list[PlayerId] = [p for p, balance in votes.items() if balance > 0]
    if len(sure) >= len(votes) - 1:
        sure = list(votes)
    return Names({label_id[p]: p for p in sure}, agree, serves)
