"""The camera setup suggested from a fitted pose (docs/COURT.md, rule 7).

The yaw is checked first: a camera turned more than DIAGONAL_YAW_DEG off the centre line is
`diagonal`, however high it is. Otherwise a camera more than HIGH_FT above the floor is
`dtl_high`, and everything else is `dtl_low`. Both numbers are provisional. The person
confirms or overrides the suggestion before saving.
"""

import math

import numpy as np

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.common import CameraSetup
from dinkdata.court.floor import rotation

DIAGONAL_YAW_DEG = 20.0
"""Provisional. A camera turned more than this off the centre line is diagonal."""
HIGH_FT = 6.56
"""Provisional, 2 m. A down-the-line camera more than this above the floor is dtl_high."""


def height_ft(camera: CameraCalibration) -> float:
    """How far the camera is above the floor. z points down, so the centre's z is negative."""
    centre = -rotation(camera.rotation).T @ np.asarray(camera.translation, dtype=float)
    return float(-centre[2])


def yaw_deg(camera: CameraCalibration) -> float:
    """How far the camera is turned off the centre line, left or right, in degrees.

    It is the angle on the floor between the optical axis and the -y direction, from the
    camera's end of the court toward the far baseline. A camera that looks straight down the
    court has 0.
    """
    forward = rotation(camera.rotation).T @ np.array([0.0, 0.0, 1.0])
    return math.degrees(math.atan2(abs(float(forward[0])), -float(forward[1])))


def suggest_setup(camera: CameraCalibration) -> CameraSetup:
    """The setup for a fitted camera: the yaw first, then the height."""
    if yaw_deg(camera) > DIAGONAL_YAW_DEG:
        return "diagonal"
    if height_ft(camera) > HIGH_FT:
        return "dtl_high"
    return "dtl_low"
