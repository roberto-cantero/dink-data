"""The calibration row: the mean held-back error of the run's calibrations (docs/EVAL.md).

The error is each calibration's `reprojection_error_px`, the mean pixel error on clicks the
fit didn't see. A calibration shared by several videos counts once, and the interval
resamples calibrations. `calibration_rows` needs no run, so `dink calibrate` work (#50) can
report it from calibrations alone.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.catalog import SETUPS
from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.eval.bootstrap import estimate, mean
from dinkdata.eval.load import EvalSet
from dinkdata.eval.metrics import Metric

STAGE = "calibration"
METRIC = "held_back_error_px"
METRICS = [Metric(STAGE, METRIC, better="lower", gold=())]


@dataclass(frozen=True)
class Measure:
    """One metric value for one camera setup, or `all`, with its 95% interval."""

    setup: str
    value: float
    lo: float
    hi: float
    n: int


def calibration_rows(cameras: Sequence[CameraCalibration]) -> list[Measure]:
    """The mean held-back error overall, then per setup in catalog order."""
    unique = {(c.camera_id, c.version): c for c in cameras}
    groups = {"all": list(unique.values())}
    for setup in SETUPS:
        members = [c for c in unique.values() if c.setup == setup]
        if members:
            groups[setup] = members
    out = []
    for setup, members in groups.items():
        if not members:
            continue
        errors = [c.reprojection_error_px for c in members]
        value, lo, hi = estimate(errors, mean)
        out.append(Measure(setup, value, lo, hi, len(errors)))
    return out


def score_calibration(eval_set: EvalSet) -> list[EvalRow]:
    if not any(v.run.events is not None for v in eval_set.videos):
        reason = "the run has no events.json, which names each video's calibration"
        return [eval_set.row(STAGE, METRIC, "all", status="not_run", reason=reason)]
    measures = calibration_rows([v.camera for v in eval_set.videos if v.camera is not None])
    if not measures:
        reason = "no events.json in the run names a calibration"
        return [eval_set.row(STAGE, METRIC, "all", status="not_measured", reason=reason)]
    return [
        eval_set.row(STAGE, METRIC, m.setup, value=m.value, lo=m.lo, hi=m.hi, n=m.n)
        for m in measures
    ]
