"""Metrics whose inputs don't exist yet. The table lists them as `not_measured` with a reason.

Each one moves to its own scorer once its input exists.
"""

from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.eval.load import EvalSet
from dinkdata.eval.metrics import Metric

NOT_MEASURED = [
    ("players", "foot_error_ft", "waits for a foot-click contract"),
    ("highlights", "marker_on_right_player", "the marker has no gold reference yet"),
    ("gpu_time", "gpu_seconds_per_video", "waits for #54 to record GPU time in a run"),
]
METRICS = [Metric("gpu_time", "gpu_seconds_per_video", better="information", gold=())]


def score_not_measured(eval_set: EvalSet) -> list[EvalRow]:
    return [
        eval_set.row(stage, metric, "all", status="not_measured", reason=reason)
        for stage, metric, reason in NOT_MEASURED
    ]
