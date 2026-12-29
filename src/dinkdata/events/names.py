"""Which player of a run is which player of the labels, at each labelled hit (DESIGN 6.7).

A run names the players on its own, so its p1 can be the labels' p3. Its tracker also trades the
ids of two partners in the middle of a game, sometimes for a few samples and sometimes for good.
One match for a whole game would then teach that the wrong player hit the ball, so each hit gets
its own.

Partners stay partners, as p1 and p2 are one team in both namings. So a game has one answer to
which team is which: the one that agrees with the most hits. Which partner is which can change at
any sample. Two things tell:

- Where the partners stand. When ids trade between two people who stand apart, each box jumps to
  where the other one was. When nobody jumps, the ids didn't trade.
- Who is nearest the ball at each hit, which is most often the hitter. That settles what the boxes
  can't: which partner is which at the start, and whether two who crossed came out with their ids
  traded.

The likeliest history of trades weighs both over the whole game (the Viterbi algorithm). A hit is
matched only when the best history with the other partner there is clearly worse, and when that
player's wrist isn't far from the ball, because a wrong match teaches a wrong hitter.

The servers in the run's events.json aren't used. A serve formation can name the server's partner
at most serves of a game, when both stand on one side of the centre line (K24).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from dinkdata.contracts.common import PlayerId, Team, team_of
from dinkdata.events.wrists import PLAYER_IDS, REACH_FT, Pair

_TEAMS: dict[Team, tuple[int, int]] = {"A": (0, 1), "B": (2, 3)}
"""The places of each team's partners in PLAYER_IDS."""

# Costs share one scale: 1 is a foot of difference between two partners' wrists at a hit.
_MOST_PER_HIT = 5.0
"""The most that one hit says. A partner's wrist can be nearer than the hitter's at a hit or two."""
_TRADE = 3.0
"""What a trade costs. One odd hit would need two, there and back, which cost more than it says.
Two clear ones in a row pay for them, when the boxes allow it."""
_LOST_FT = 2 * REACH_FT
"""A hitter's wrist is never this far from the ball. When it is, the tracker had lost the hitter
and their id was on somebody else."""
_SURE = 2.0
"""How much worse the other partner must be for a match."""
_BLIND_S = 1.0
"""Farther than this from any sample with both partners, the boxes can't say who is who at a hit."""
_MOST_PER_STEP = 15.0
"""The most that the boxes say between two samples."""
_STILL = 0.15
"""Body heights that a box moves between samples without the player moving."""
_SPEED = 2.0
"""Body heights a second. A box that moved much faster belongs to somebody else."""


@dataclass(frozen=True)
class LabelledHit:
    id: str
    """The hit's event id."""
    t: float
    player: PlayerId
    away_ft: np.ndarray
    """(4,): how far each of the run's players has a wrist from the ball. NaN when not seen."""


@dataclass(frozen=True)
class Swap:
    team: Team
    """The run's team whose partners traded ids."""
    t: float
    """The first sample after it."""


@dataclass(frozen=True)
class Names:
    run_id: dict[str, PlayerId]
    """The run's id of the player who hit the ball, by the hit's event id. Hits whose player isn't
    clear are missing."""
    agree: int
    """The matched hits whose player is also the nearest to the ball."""
    hits: int
    """The labelled hits with a player."""
    swaps: tuple[Swap, ...]
    """The trades between a team's first and last labelled hit."""


def match_names(hits: Sequence[LabelledHit], pairs: Mapping[Team, Pair]) -> Names:
    """Match the hitter of each hit of one game of the labels. `pairs` says where the run saw the
    partners of each of its teams."""
    run_id: dict[str, PlayerId] = {}
    swaps: list[Swap] = []
    crossed = _teams_crossed(hits)
    if crossed is not None:
        for team, places in _TEAMS.items():
            run_team: Team = team if not crossed else ("B" if team == "A" else "A")
            of_team = [h for h in hits if team_of(h.player) == team]
            players, traded = _match_partners(
                of_team, places, _TEAMS[run_team], pairs.get(run_team)
            )
            run_id |= players
            swaps += [Swap(run_team, t) for t in traded]
    agree = sum(
        h.id in run_id
        and bool(np.isfinite(h.away_ft).any())
        and PLAYER_IDS[int(np.nanargmin(h.away_ft))] == run_id[h.id]
        for h in hits
    )
    return Names(run_id, agree, len(hits), tuple(sorted(swaps, key=lambda s: s.t)))


def _teams_crossed(hits: Sequence[LabelledHit]) -> bool | None:
    """Whether the run's team A is the labels' team B. None when as many hits say so as not."""
    votes = 0
    for h in hits:
        if np.isfinite(h.away_ft).any() and np.ptp(h.away_ft) != 0:
            near = PLAYER_IDS[int(np.nanargmin(h.away_ft))]
            votes += 1 if team_of(near) == team_of(h.player) else -1
    return None if votes == 0 else votes < 0


def _match_partners(
    hits: Sequence[LabelledHit],
    labelled: tuple[int, int],
    run: tuple[int, int],
    pair: Pair | None,
) -> tuple[dict[str, PlayerId], list[float]]:
    """The run's id of each hitter of one team, and when its partners traded ids."""
    if not hits:
        return {}, []
    times = pair.t if pair is not None and len(pair.t) else np.zeros(1)
    # State 0 is "the first partner of the labels has the run's first id", and 1 the other way.
    at = [_nearest(times, h.t) for h in hits]
    cost = np.zeros((len(times), 2))
    for h, k in zip(hits, at, strict=True):
        first = labelled.index(PLAYER_IDS.index(h.player))
        says = _says(h.away_ft[run[first]], h.away_ft[run[1 - first]])
        cost[k] += (max(-says, 0.0), max(says, 0.0))
    jumped = _jumps(pair) if pair is not None and len(pair.t) > 1 else np.zeros(0)
    stay, trade = np.maximum(jumped, 0.0), _TRADE + np.maximum(-jumped, 0.0)
    total = _best_through(cost, stay, trade)
    state = np.argmin(total, axis=1)
    margin = np.abs(total[:, 0] - total[:, 1])
    trades = np.flatnonzero(np.diff(state))
    first_hit, last_hit = min(h.t for h in hits), max(h.t for h in hits)
    found: dict[str, PlayerId] = {}
    for h, k in zip(hits, at, strict=True):
        before = int(np.searchsorted(times, h.t)) - 1
        # The wrist of a hit between the two samples of a jump is between two people.
        during = before in trades and jumped[before] > _TRADE and h.t != times[before + 1]
        if margin[k] < _SURE or during:
            continue
        slot = labelled.index(PLAYER_IDS.index(h.player)) ^ int(state[k])
        place, partner = run[slot], run[1 - slot]
        blind = abs(times[k] - h.t) > _BLIND_S
        if blind and _says(h.away_ft[partner], h.away_ft[place]) > _SURE:
            continue  # the partner is clearly nearer, and no box says the ids stayed as they were
        if not h.away_ft[place] > _LOST_FT:  # NaN when nobody saw them, which teaches nothing wrong
            found[h.id] = PLAYER_IDS[place]
    return found, [float(t) for t in times[trades + 1] if first_hit < t <= last_hit]


def _says(own: float, partner: float) -> float:
    """How much a hit says that the hitter has the first id and not the partner's. A player who
    wasn't seen could be anywhere, so they count as just out of reach."""
    if not np.isfinite(own) and not np.isfinite(partner):
        return 0.0
    own = own if np.isfinite(own) else _LOST_FT
    partner = partner if np.isfinite(partner) else _LOST_FT
    return float(np.clip(partner - own, -_MOST_PER_HIT, _MOST_PER_HIT))


def _jumps(pair: Pair) -> np.ndarray:
    """(N - 1,): how much the boxes say that the ids traded between two samples. Negative when the
    partners stayed where they were."""
    kept = np.linalg.norm(np.diff(pair.xy, axis=0), axis=2).sum(axis=1)
    traded = np.linalg.norm(pair.xy[1:] - pair.xy[:-1, ::-1], axis=2).sum(axis=1)
    height = (pair.height[1:] + pair.height[:-1]) / 2
    expected = _STILL + _SPEED * np.diff(pair.t)
    return np.clip((kept - traded) / height / expected, -_MOST_PER_STEP, _MOST_PER_STEP)


def _best_through(cost: np.ndarray, stay: np.ndarray, trade: np.ndarray) -> np.ndarray:
    """(N, 2): the cost of the best history that is in each state at each sample."""
    forward, back = cost.copy(), np.zeros_like(cost)
    for k in range(1, len(cost)):
        same, other = forward[k - 1] + stay[k - 1], forward[k - 1, ::-1] + trade[k - 1]
        forward[k] += np.minimum(same, other)
    for k in range(len(cost) - 2, -1, -1):
        ahead = back[k + 1] + cost[k + 1]
        back[k] = np.minimum(ahead + stay[k], ahead[::-1] + trade[k])
    return forward + back


def _nearest(times: np.ndarray, t: float) -> int:
    return int(np.argmin(np.abs(times - t)))
