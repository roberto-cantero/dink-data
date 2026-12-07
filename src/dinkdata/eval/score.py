"""The score layer of `dink eval`: every stage's pure scorer, in table order.

Each metric ticket adds its `score_<stage>(eval_set) -> list[EvalRow]` to `SCORERS`, and its
module's `METRICS` to `METRICS`, which tells `--against` which way each metric is better.
"""

from collections.abc import Callable

from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.eval import bounces, calibration, events, pending
from dinkdata.eval.bounces import score_bounces
from dinkdata.eval.calibration import score_calibration
from dinkdata.eval.events import score_attribution, score_events
from dinkdata.eval.load import EvalSet
from dinkdata.eval.metrics import Metric
from dinkdata.eval.pending import score_not_measured

SCORERS: list[Callable[[EvalSet], list[EvalRow]]] = [
    score_calibration,
    score_events,
    score_attribution,
    score_bounces,
    score_not_measured,
]
METRICS: list[Metric] = [
    *calibration.METRICS,
    *events.METRICS,
    *bounces.METRICS,
    *pending.METRICS,
]


def score(eval_set: EvalSet) -> list[EvalRow]:
    return [row for scorer in SCORERS for row in scorer(eval_set)]
