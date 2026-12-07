"""Rows for a ratio, or another statistic, pooled over games, overall and per camera setup.

Recall, hitter accuracy and mean position error are all a sum over games divided by another
sum over games. Each game gives its two parts, and the interval resamples whole games.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

from dinkdata.contracts.catalog import SETUPS
from dinkdata.contracts.common import CameraSetup
from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.eval.bootstrap import estimate
from dinkdata.eval.load import EvalSet


@dataclass(frozen=True)
class GameRatio:
    """One game's part of a ratio. `den` is 0 when the game has nothing to measure."""

    setup: CameraSetup | None
    num: float
    den: int
    empty: str
    """Why `den` is 0, when it is. It becomes the reason when no game has anything."""
    n: int | None = None
    """The game's sample size, when it isn't `den`."""


G = TypeVar("G", bound=GameRatio)


def ratio_rows(
    eval_set: EvalSet, stage: str, metric: str, games: Sequence[GameRatio]
) -> list[EvalRow]:
    """`pooled_rows` for the ratio itself."""
    return pooled_rows(eval_set, stage, metric, games, _ratio)


def pooled_rows(
    eval_set: EvalSet,
    stage: str,
    metric: str,
    games: Sequence[G],
    statistic: Callable[[Sequence[G]], float],
) -> list[EvalRow]:
    """The statistic pooled over every game, then per setup in catalog order.

    The row's `n` is the total sample size, such as gold events or matched hits. A game with
    nothing to measure is left out. A setup where no game has anything is `not_measured`.
    `games` holds at least one game.
    """
    rows = []
    for setup in ("all", *SETUPS):
        members = [g for g in games if setup in ("all", g.setup)]
        measured = [g for g in members if g.den > 0]
        if measured:
            value, lo, hi = estimate(measured, statistic)
            n = sum(g.den if g.n is None else g.n for g in measured)
            rows.append(eval_set.row(stage, metric, setup, value=value, lo=lo, hi=hi, n=n))
        elif members:
            reason = ", ".join(dict.fromkeys(g.empty for g in members))
            if setup != "all":
                reason = f"{setup}: {reason}"
            rows.append(eval_set.row(stage, metric, setup, status="not_measured", reason=reason))
    return rows


def _ratio(games: Sequence[GameRatio]) -> float:
    return math.fsum(g.num for g in games) / sum(g.den for g in games)
