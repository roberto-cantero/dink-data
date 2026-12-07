"""The score layer of `dink eval`: every stage's pure scorer, in table order.

Each metric ticket adds its `score_<stage>(eval_set) -> list[EvalRow]` to `SCORERS`.
"""

from collections.abc import Callable

from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.eval.ball import score_ball
from dinkdata.eval.calibration import score_calibration
from dinkdata.eval.load import EvalSet
from dinkdata.eval.pending import score_not_measured

SCORERS: list[Callable[[EvalSet], list[EvalRow]]] = [
    score_calibration,
    score_ball,
    score_not_measured,
]


def score(eval_set: EvalSet) -> list[EvalRow]:
    return [row for scorer in SCORERS for row in scorer(eval_set)]
