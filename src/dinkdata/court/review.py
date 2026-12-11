"""The review error, which flags a calibration for a person to check (docs/COURT.md, #165).

The held-back error in `camera.json` refits without one keypoint at a time but keeps every
line point. A drafted corner sits where its two snapped lines cross, so those line points
place it again in the refit and hide a corner in the wrong place. The review error refits
without the keypoint and without every line point within NEARBY_FT of it on the floor, so the
rest of the court predicts it. A line left with fewer than MIN_LINE_POINTS points is dropped
from that refit, as `clicks.json` never holds a shorter line. #165 compares this measure with
others.

It is computed from `clicks.json`, so `camera.json` v1 and its `reprojection_error_px` keep
their meaning. A calibration whose review error is over the threshold is flagged for review,
never rejected (docs/COURT.md).

scipy is imported inside the solver's functions, so this module imports without the `cv` extra.
"""

from dataclasses import dataclass, replace

import numpy as np

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.camera_clicks import MIN_LINE_POINTS, CameraClicks, FloorKeypoint
from dinkdata.court.floor import image_to_court
from dinkdata.court.keypoints import KEYPOINTS
from dinkdata.court.solver import _best_fit, _fit, _Problem, _project

NEARBY_FT = 3.0
"""Line points this close to a keypoint on the floor leave the refit with it."""

REVIEW_THRESHOLD_PX = 6.0
"""The review error over which a calibration is flagged, in pixels at 1080p. It is the 95th
percentile of the 131 calibrations Robby approved in #50 (5.86 px), rounded up to the next
0.5 px (docs/COURT.md)."""

THRESHOLD_HEIGHT = 1080
"""The image height REVIEW_THRESHOLD_PX is measured at."""


@dataclass(frozen=True)
class Review:
    """A calibration's review error and whether it needs a person's review."""

    held_back_px: dict[FloorKeypoint, float]
    """Each floor keypoint's error, in pixels, refit without it and its nearby line points."""
    error_px: float
    """The mean of `held_back_px`."""
    threshold_px: float

    @property
    def flagged(self) -> bool:
        return self.error_px > self.threshold_px


def review_threshold_px(image_height: int) -> float:
    """REVIEW_THRESHOLD_PX scaled to an image `image_height` pixels high."""
    return REVIEW_THRESHOLD_PX * image_height / THRESHOLD_HEIGHT


def review(clicks: CameraClicks, camera: CameraCalibration) -> Review:
    """The review error of `camera`, the calibration saved from `clicks`.

    `camera` finds which line points lie near each keypoint on the floor. The refits start
    from a fresh single-camera fit of the clicks, as `solve` does, so for a camera from a
    joint fit (`court.joint`) the review error measures its clicks alone. Raises `ValueError`
    when `camera` is another camera or version than `clicks`, and a `CalibrationError` when a
    refit fails.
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
    for n, name in enumerate(problem.keypoint_names):
        here = np.array(KEYPOINTS[name][:2])
        lines = []
        for (line, ends, points), floor in zip(problem.lines, floors, strict=True):
            # A point the camera can't place on the floor (NaN) is never near, so it stays.
            kept = points[~(np.linalg.norm(floor - here, axis=1) <= NEARBY_FT)]
            if len(kept) >= MIN_LINE_POINTS:
                lines.append((line, ends, kept))
        without = replace(problem.without_keypoint(n), lines=lines)
        refit, _ = _fit(without, params, what=f"the review refit without {name}")
        pixel = _project(refit, problem.keypoint_court[n : n + 1], size)[0]
        held_back[name] = float(np.linalg.norm(pixel - problem.keypoint_px[n]))

    return Review(
        held_back_px=held_back,
        error_px=float(np.mean(list(held_back.values()))),
        threshold_px=review_threshold_px(size[1]),
    )
