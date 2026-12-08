"""The ball rows: the run's `ball.parquet` against `ball_labels` (docs/EVAL.md, "Ball rows").

Ball labels cover short clips, so only labelled frames count. A prediction on an unlabelled
frame is neither right nor wrong. A visible prediction within the radius of a visible gold ball
is right. One outside the radius is both a false positive and a false negative, and one on a
frame where gold hides the ball is a false positive. A labelled frame with no row in
`ball.parquet` has no prediction.

The radii are pixels at 1080p. Positions are in the video's own pixels, so each error is scaled
by the video's height first. The height comes from the video's calibration. A video the run has
`ball.parquet` for but no calibration gives no errors, so it is left out and listed in the notes.
The median error is over the frames matched at its radius.

The gate rows use the frames a person judged. These are the clicked balls and every hidden
frame. A hidden frame's `clicked` can't be used to choose, because CVAT sets it only where the
labeller switched the track to outside, and `dinkdata.ball.cvat` writes false for the rest of
the gap and for frames with no track. Nothing was interpolated there: the labeller said the ball
can't be seen. The `filled_` rows use only the visible frames CVAT filled between clicks.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from dinkdata.contracts.catalog import SETUPS
from dinkdata.contracts.common import CameraSetup
from dinkdata.contracts.eval_rows import EvalRow, Status
from dinkdata.contracts.tables import column
from dinkdata.eval.bootstrap import estimate
from dinkdata.eval.load import BALL_KIND, EvalSet, VideoInputs
from dinkdata.eval.metrics import Better, Metric
from dinkdata.eval.missed import BALL_STAGE, stage_has_run

STAGE = "ball"
RADII_PX = (5, 10, 20)
"""At 1080p. The Ball v1 gate reads 10."""
REFERENCE_HEIGHT = 1080
FILLED = "filled_"
"""Starts the name of each metric over the frames CVAT filled between clicks."""


@dataclass(frozen=True)
class VideoBalls:
    """One video's frames of one kind. Ball labels have no game, so the bootstrap resamples whole
    videos instead of whole games."""

    setup: CameraSetup | None
    frames: int
    gold: int
    """Frames where gold has a ball."""
    predicted: int
    """Frames where the run has a ball."""
    errors: np.ndarray
    """Pixels at 1080p, for each frame where gold and the run both have a ball."""
    has_run: bool

    def matched(self, radius: float) -> int:
        return int(np.count_nonzero(self.errors <= radius))


@dataclass(frozen=True)
class BallMetric:
    name: str
    value: Callable[[Sequence[VideoBalls]], float]
    """NaN when there is nothing to divide by."""
    size: Callable[[VideoBalls], int]
    undefined: str
    """The reason to give when the value is NaN."""
    needs_run: bool
    """True for a metric over predictions or matches, which leaves out a video with no run file."""
    better: Better = "higher"


def score_ball(eval_set: EvalSet) -> list[EvalRow]:
    """The gate rows, then the same metrics over filled frames."""
    labelled = [v for v in eval_set.videos if v.gold_ball is not None]
    videos = [v for v in labelled if not _unsized(v)]
    status: Status = "not_measured"
    blocked = None
    if not stage_has_run(eval_set, BALL_STAGE):
        status, blocked = "not_run", "the run has no ball.parquet on any video of the split"
    elif len(videos) < len(labelled) and all(v.best_camera is None for v in labelled):
        blocked = "no video with ball labels has a calibration for its image size"
    rows = []
    for prefix, kind, pick in (
        ("", "clicked or hidden", lambda visible, clicked: clicked | ~visible),
        (FILLED, "filled", lambda visible, clicked: visible & ~clicked),
    ):
        balls = [b for v in videos if (b := _video_balls(v, pick)).frames]
        for metric in BALL_METRICS:
            name = prefix + metric.name
            if blocked is None and balls:
                rows += _metric_rows(eval_set, name, metric, balls)
            else:
                reason = blocked or f"no scored video has {kind} frames"
                rows.append(eval_set.row(STAGE, name, "all", status=status, reason=reason))
    return rows


def unsized_notes(eval_set: EvalSet) -> list[str]:
    """One note for the report per video left out because nothing gives its image size."""
    return [
        f"Left {v.video_id} out of the ball rows: its camera has no calibration, which gives "
        "the image size."
        for v in eval_set.videos
        if _unsized(v)
    ]


def _unsized(video: VideoInputs) -> bool:
    """The run has ball positions to score, but no calibration gives the image size. A video
    without ball.parquet needs no size, because all its balls are missed."""
    return video.gold_ball is not None and video.run.ball is not None and video.best_camera is None


def _metric_rows(
    eval_set: EvalSet, name: str, metric: BallMetric, balls: Sequence[VideoBalls]
) -> list[EvalRow]:
    """The metric over every video, then per setup in catalog order."""
    rows = []
    for setup in ("all", *SETUPS):
        group = [b for b in balls if setup in ("all", b.setup)]
        if not group:
            continue
        counted = [b for b in group if b.has_run or not metric.needs_run]
        if math.isnan(metric.value(counted)):
            reason = f"{setup}: {metric.undefined}"
            rows.append(eval_set.row(STAGE, name, setup, status="not_measured", reason=reason))
            continue
        value, lo, hi = estimate(counted, metric.value)
        n = sum(metric.size(b) for b in counted)
        rows.append(eval_set.row(STAGE, name, setup, value=value, lo=lo, hi=hi, n=n))
    return rows


def _metrics(radius: int) -> list[BallMetric]:
    def matched(balls: Sequence[VideoBalls]) -> int:
        return sum(b.matched(radius) for b in balls)

    def precision(balls: Sequence[VideoBalls]) -> float:
        return _ratio(matched(balls), sum(b.predicted for b in balls))

    def recall(balls: Sequence[VideoBalls]) -> float:
        return _ratio(matched(balls), sum(b.gold for b in balls))

    def f1(balls: Sequence[VideoBalls]) -> float:
        return _ratio(2 * matched(balls), sum(b.predicted + b.gold for b in balls))

    def median_error(balls: Sequence[VideoBalls]) -> float:
        errors = np.concatenate([np.empty(0), *(b.errors for b in balls)])
        near = errors[errors <= radius]
        return float(np.median(near)) if near.size else math.nan

    return [
        BallMetric(
            f"precision_{radius}px",
            precision,
            lambda b: b.predicted,
            "the run marks no ball on the scored frames",
            needs_run=True,
        ),
        BallMetric(
            f"recall_{radius}px",
            recall,
            lambda b: b.gold,
            "gold has no visible ball on the scored frames",
            needs_run=False,
        ),
        BallMetric(
            f"f1_{radius}px",
            f1,
            lambda b: b.frames,
            "neither gold nor the run has a ball",
            needs_run=False,
        ),
        BallMetric(
            f"median_error_{radius}px",
            median_error,
            lambda b: b.matched(radius),
            f"no prediction is within {radius} px",
            needs_run=True,
            better="lower",
        ),
    ]


BALL_METRICS = [metric for radius in RADII_PX for metric in _metrics(radius)]
METRICS = [
    Metric(STAGE, prefix + m.name, better=m.better, gold=(BALL_KIND,))
    for prefix in ("", FILLED)
    for m in BALL_METRICS
]


def _ratio(top: int, bottom: int) -> float:
    return top / bottom if bottom else math.nan


def _video_balls(
    video: VideoInputs, pick: Callable[[np.ndarray, np.ndarray], np.ndarray]
) -> VideoBalls:
    """Count the labelled frames that `pick` chooses from their `visible` and `clicked`."""
    assert video.gold_ball is not None
    gold = video.gold_ball.data
    gold = gold.filter(pa.array(pick(column(gold, "visible"), column(gold, "clicked"))))
    gold_seen = column(gold, "visible")
    predicted, errors = 0, np.empty(0)
    run = video.run.ball
    if run is not None:
        assert video.best_camera is not None
        _, in_gold, in_run = np.intersect1d(
            column(gold, "frame"), column(run, "frame"), assume_unique=True, return_indices=True
        )
        run_seen = column(run, "visible")[in_run]
        predicted = int(run_seen.sum())
        both = gold_seen[in_gold] & run_seen
        dx, dy = (
            column(run, axis)[in_run][both].astype(float) - column(gold, axis)[in_gold][both]
            for axis in ("x", "y")
        )
        errors = np.hypot(dx, dy) * REFERENCE_HEIGHT / video.best_camera.image_size.height
    return VideoBalls(
        setup=video.setup,
        frames=len(gold),
        gold=int(gold_seen.sum()),
        predicted=predicted,
        errors=errors,
        has_run=run is not None,
    )
