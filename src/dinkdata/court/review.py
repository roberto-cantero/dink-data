"""The review error, which flags a calibration for a person to check (docs/COURT.md, #165).

The held-back error in `camera.json` refits without one keypoint at a time but keeps every
line point. A drafted corner sits where its two snapped lines cross, so those line points
place it again in the refit and hide a corner in the wrong place. The review error refits
without the keypoint and without every line point within NEARBY_FT of it on the floor, so the
rest of the court predicts it. A line left with fewer than MIN_LINE_POINTS points is dropped
from that refit, as `clicks.json` never holds a shorter line. #165 compares this measure with
others.

The mean review error misses one bad keypoint among a dozen good ones, so a keypoint whose own
held-back error (refit without it alone, as `solve` does) is over KEYPOINT_THRESHOLD_PX flags
the calibration too. The review error isn't used for that, because the refit extrapolates near
the camera once a keypoint's nearby points are dropped. On 4 of the 105 approved train and dev
calibrations it puts a near-baseline keypoint 24 to 63 px off.

It is computed from `clicks.json`, so `camera.json` v1 and its `reprojection_error_px` keep
their meaning. A calibration over either threshold is flagged for review, never rejected
(docs/COURT.md).

scipy is imported inside the solver's functions, so this module imports without the `cv` extra.
"""

from dataclasses import dataclass, replace

import numpy as np

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.camera_clicks import MIN_LINE_POINTS, CameraClicks, FloorKeypoint
from dinkdata.court.floor import image_to_court
from dinkdata.court.keypoints import KEYPOINTS
from dinkdata.court.solver import (
    MIN_HELD_BACK_LINES,
    MIN_KEYPOINTS,
    HeldBackErrorUndefined,
    _best_fit,
    _fit,
    _Problem,
    _project,
)

NEARBY_FT = 3.0
"""Line points this close to a keypoint on the floor leave the refit with it."""

REVIEW_THRESHOLD_PX = 6.0
"""The review error over which a calibration is flagged, in pixels at 1080p. It is the 95th
percentile of the 105 train and dev calibrations Robby approved in #50 (5.92 px), rounded to
the nearest 0.5 px. Test cameras never set it (docs/COURT.md)."""

KEYPOINT_THRESHOLD_PX = 12.0
"""The held-back error of one keypoint over which a calibration is flagged, in pixels at 1080p.
It is the 95th percentile of the worst keypoint of each of those 105 train and dev calibrations
(12.10 px), rounded to the nearest 0.5 px. Test cameras never set it (docs/COURT.md)."""

THRESHOLD_HEIGHT = 1080
"""The image height both thresholds are measured at."""


@dataclass(frozen=True)
class Review:
    """A calibration's review error and whether it needs a person's review."""

    held_back_px: dict[FloorKeypoint, float]
    """Each floor keypoint's error, in pixels, refit without it and its nearby line points."""
    error_px: float
    """The mean of `held_back_px`."""
    threshold_px: float
    keypoint_px: dict[FloorKeypoint, float]
    """Each floor keypoint's error, in pixels, refit without it alone."""
    keypoint_threshold_px: float

    @property
    def reasons(self) -> list[str]:
        """Why the calibration is flagged, empty when it isn't."""
        reasons = []
        if self.error_px > self.threshold_px:
            reasons.append(
                f"its review error is {self.error_px:.2f} px, over {self.threshold_px:.2f} px"
            )
        for name, error in self.keypoint_px.items():
            if error > self.keypoint_threshold_px:
                reasons.append(
                    f"{name}'s held-back error is {error:.2f} px, "
                    f"over {self.keypoint_threshold_px:.2f} px"
                )
        return reasons

    @property
    def flagged(self) -> bool:
        return bool(self.reasons)


def review_threshold_px(image_height: int, threshold_px: float = REVIEW_THRESHOLD_PX) -> float:
    """`threshold_px`, measured at 1080p, scaled to an image `image_height` pixels high."""
    return threshold_px * image_height / THRESHOLD_HEIGHT


def review(clicks: CameraClicks, camera: CameraCalibration) -> Review:
    """The review error of `camera`, the calibration saved from `clicks`.

    `camera` finds which line points lie near each keypoint on the floor. The refits start
    from a fresh single-camera fit of the clicks, as `solve` does, so for a camera from a
    joint fit (`court.joint`) the review error measures its clicks alone. Raises `ValueError`
    when `camera` is another camera or version than `clicks`, `HeldBackErrorUndefined` when a
    refit would have too little to fit, and a `CalibrationError` when a refit fails.
    `keypoint_px` matches `solve`'s `held_back_px`.
    """
    if (camera.camera_id, camera.version) != (clicks.camera_id, clicks.version):
        raise ValueError(
            f"{camera.camera_id} v{camera.version} wasn't saved from the clicks of "
            f"{clicks.camera_id} v{clicks.version}"
        )
    problem = _Problem.from_clicks(clicks)
    problem.check_enough_keypoints()
    params = _best_fit(problem)
    size = problem.image_size
    floors = [image_to_court(camera, points, video_size=size) for _, _, points in problem.lines]

    held_back: dict[FloorKeypoint, float] = {}
    alone: dict[FloorKeypoint, float] = {}
    for n, name in enumerate(problem.keypoint_names):
        alone[name] = _held_back_px(problem, params, n, problem.without_keypoint(n))
        here = np.array(KEYPOINTS[name][:2])
        lines = []
        for (line, ends, points), floor in zip(problem.lines, floors, strict=True):
            # A point the camera can't place on the floor (NaN) is never near, so it stays.
            kept = points[~(np.linalg.norm(floor - here, axis=1) <= NEARBY_FT)]
            if len(kept) >= MIN_LINE_POINTS:
                lines.append((line, ends, kept))
        without = replace(problem.without_keypoint(n), lines=lines)
        if len(without.keypoint_names) < MIN_KEYPOINTS and len(lines) < MIN_HELD_BACK_LINES:
            raise HeldBackErrorUndefined(
                f"the review refit without {name} has {len(without.keypoint_names)} floor "
                f"keypoints and line points on {len(lines)} court lines once the points within "
                f"{NEARBY_FT:g} ft of it are dropped, and needs them on {MIN_HELD_BACK_LINES}. "
                "The review error is undefined. Click points farther along the lines."
            )
        held_back[name] = _held_back_px(problem, params, n, without)

    return Review(
        held_back_px=held_back,
        error_px=float(np.mean(list(held_back.values()))),
        threshold_px=review_threshold_px(size[1]),
        keypoint_px=alone,
        keypoint_threshold_px=review_threshold_px(size[1], KEYPOINT_THRESHOLD_PX),
    )


def _held_back_px(problem: _Problem, params: np.ndarray, n: int, without: _Problem) -> float:
    """Keypoint `n`'s distance, in pixels, from where the refit of `without` puts it."""
    name = problem.keypoint_names[n]
    refit, _ = _fit(without, params, what=f"the review refit without {name}")
    pixel = _project(refit, problem.keypoint_court[n : n + 1], problem.image_size)[0]
    return float(np.linalg.norm(pixel - problem.keypoint_px[n]))
