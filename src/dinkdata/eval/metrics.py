"""What a scorer declares about each of its metrics, so `--against` can judge a change.

Each scorer module lists its metrics in `METRICS`, next to the scorer, and `score.METRICS`
joins the lists. A metric that isn't declared is still compared, but gets no verdict.
"""

from dataclasses import dataclass
from typing import Literal

from dinkdata.eval.load import GoldKind

Better = Literal["higher", "lower", "information"]


@dataclass(frozen=True)
class Metric:
    """One metric, by the `stage` and `metric` of its rows."""

    stage: str
    name: str
    better: Better
    """Which way is better. `information` is shown without a verdict, such as GPU time."""
    gold: tuple[GoldKind, ...]
    """The gold it is scored on. Its recordings count as the games behind a setup's number.
    Empty for a metric that needs no gold, whose `n` counts instead."""
