"""95% intervals from a bootstrap over whole games (docs/EVAL.md, "Rules").

Rallies and events inside one game are not independent, so a resample draws whole games with
replacement and the statistic pools them. 2,000 resamples with a fixed seed make every
interval reproducible.
"""

import math
from collections.abc import Callable, Sequence
from typing import TypeVar

import numpy as np

T = TypeVar("T")

RESAMPLES = 2000
SEED = 0
LEVEL = 0.95


def mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def bootstrap_ci(
    games: Sequence[T],
    statistic: Callable[[Sequence[T]], float],
    *,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    level: float = LEVEL,
) -> tuple[float, float]:
    """The `level` interval of `statistic` over `resamples` resamples of whole `games`.

    Each game is whatever the statistic pools, such as one number or a (matched, gold) pair.
    A resample whose statistic is NaN, such as recall with no gold events, is skipped. One game
    gives a zero-width interval.
    """
    if not games:
        raise ValueError("bootstrap_ci needs at least one game, and got no games")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(games), size=(resamples, len(games)))
    values = np.array([statistic([games[i] for i in draw]) for draw in draws], dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        raise ValueError("every resample gave NaN, so there is no interval")
    tail = (1 - level) / 2
    lo, hi = np.quantile(values, [tail, 1 - tail])
    return float(lo), float(hi)


def estimate(
    games: Sequence[T], statistic: Callable[[Sequence[T]], float]
) -> tuple[float, float, float]:
    """The statistic on all `games`, and its interval widened to hold it.

    A percentile interval can leave out the full-sample value, as pooled precision or recall
    can with few games. `EvalRow` needs lo <= value <= hi, so every scorer takes its value
    and interval from here.
    """
    value = statistic(games)
    lo, hi = bootstrap_ci(games, statistic)
    return value, min(lo, value), max(hi, value)
