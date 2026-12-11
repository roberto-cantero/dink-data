"""The calibration rows: the run's calibrations' held-back error, review error and the share
flagged for review (docs/EVAL.md, docs/COURT.md).

The held-back error is each calibration's `reprojection_error_px`, the mean pixel error on
keypoints the fit didn't see. The review error (`dinkdata.court.review`) also leaves out the
line points near each keypoint, and comes from the calibration's `clicks.json`. A calibration
whose review error is over the threshold is flagged for a person to look at, and the notes name
it. A calibration shared by several videos counts once, and the interval resamples
calibrations. `calibration_rows` needs no run, so `dink calibrate` work (#50) can report it
from calibrations alone.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TypeVar

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.camera_clicks import CameraClicks
from dinkdata.contracts.catalog import SETUPS
from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.court.review import Review, review
from dinkdata.court.solver import CalibrationError
from dinkdata.eval.bootstrap import estimate, mean
from dinkdata.eval.load import EvalSet
from dinkdata.eval.metrics import Metric

STAGE = "calibration"
METRIC = "held_back_error_px"
REVIEW_METRIC = "review_error_px"
FLAGGED_METRIC = "flagged_for_review"
METRICS = [
    Metric(STAGE, METRIC, better="lower", gold=()),
    Metric(STAGE, REVIEW_METRIC, better="lower", gold=()),
    Metric(STAGE, FLAGGED_METRIC, better="lower", gold=()),
]


T = TypeVar("T")


@dataclass(frozen=True)
class Measure:
    """One metric value for one camera setup, or `all`, with its 95% interval."""

    setup: str
    value: float
    lo: float
    hi: float
    n: int


@dataclass(frozen=True)
class Reviewed:
    """A calibration with its review."""

    camera: CameraCalibration
    review: Review


def calibration_rows(cameras: Sequence[CameraCalibration]) -> list[Measure]:
    """The mean held-back error overall, then per setup in catalog order."""
    unique = {(c.camera_id, c.version): c for c in cameras}
    return _measures(
        list(unique.values()), lambda c: c.reprojection_error_px, setup=lambda c: c.setup
    )


def review_rows(reviewed: Sequence[Reviewed]) -> tuple[list[Measure], list[Measure]]:
    """The mean review error and the share of calibrations flagged for review, each overall
    and then per setup in catalog order."""
    unique = list({(r.camera.camera_id, r.camera.version): r for r in reviewed}.values())
    errors = _measures(unique, lambda r: r.review.error_px, setup=lambda r: r.camera.setup)
    flagged = _measures(unique, lambda r: float(r.review.flagged), setup=lambda r: r.camera.setup)
    return errors, flagged


def _measures(
    items: Sequence[T], value: Callable[[T], float], setup: Callable[[T], str | None]
) -> list[Measure]:
    groups = {"all": list(items)}
    for name in SETUPS:
        members = [i for i in items if setup(i) == name]
        if members:
            groups[name] = members
    out = []
    for name, members in groups.items():
        if not members:
            continue
        values = [value(m) for m in members]
        mid, lo, hi = estimate(values, mean)
        out.append(Measure(name, mid, lo, hi, len(values)))
    return out


def reviewed(eval_set: EvalSet) -> tuple[list[Reviewed], list[str]]:
    """The review of each calibration the run names that has its clicks, and notes on the
    ones left out or flagged."""
    pairs = {
        (v.camera.camera_id, v.camera.version): (v.camera, v.camera_clicks)
        for v in eval_set.videos
        if v.camera is not None
    }
    out, notes = [], []
    for (camera_id, version), (camera, clicks) in pairs.items():
        name = f"{camera_id} v{version}"
        if clicks is None:
            notes.append(f"{name} has no clicks.json, so the review rows leave it out.")
            continue
        try:
            result = _review(clicks.model_dump_json(), camera.model_dump_json())
        except CalibrationError as error:
            notes.append(f"{name} has no review error, so the review rows leave it out: {error}")
            continue
        out.append(Reviewed(camera, result))
        if result.flagged:
            notes.append(
                f"{name} is flagged for review: its review error is {result.error_px:.2f} px, "
                f"over {result.threshold_px:.2f} px."
            )
    return out, notes


@lru_cache(maxsize=256)
def _review(clicks: str, camera: str) -> Review:
    """`review` from the files' JSON, so the rows and the notes fit each calibration once."""
    return review(
        CameraClicks.model_validate_json(clicks), CameraCalibration.model_validate_json(camera)
    )


def review_notes(eval_set: EvalSet) -> list[str]:
    return reviewed(eval_set)[1]


def score_calibration(eval_set: EvalSet) -> list[EvalRow]:
    if not any(v.run.events is not None for v in eval_set.videos):
        reason = "the run has no events.json, which names each video's calibration"
        return [
            eval_set.row(STAGE, metric, "all", status="not_run", reason=reason)
            for metric in (METRIC, REVIEW_METRIC, FLAGGED_METRIC)
        ]
    measures = calibration_rows([v.camera for v in eval_set.videos if v.camera is not None])
    if not measures:
        reason = "no events.json in the run names a calibration"
        return [
            eval_set.row(STAGE, metric, "all", status="not_measured", reason=reason)
            for metric in (METRIC, REVIEW_METRIC, FLAGGED_METRIC)
        ]
    rows = _rows(eval_set, METRIC, measures)
    errors, flagged = review_rows(reviewed(eval_set)[0])
    if not errors:
        reason = "no calibration the run names has a clicks.json the solver can refit"
        return rows + [
            eval_set.row(STAGE, metric, "all", status="not_measured", reason=reason)
            for metric in (REVIEW_METRIC, FLAGGED_METRIC)
        ]
    return rows + _rows(eval_set, REVIEW_METRIC, errors) + _rows(eval_set, FLAGGED_METRIC, flagged)


def _rows(eval_set: EvalSet, metric: str, measures: list[Measure]) -> list[EvalRow]:
    return [
        eval_set.row(STAGE, metric, m.setup, value=m.value, lo=m.lo, hi=m.hi, n=m.n)
        for m in measures
    ]
