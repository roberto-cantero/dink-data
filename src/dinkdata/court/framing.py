"""The camera's framing: whether all four court corners are in frame (DESIGN 6.6 step 6).

The partner-identity spike (#31) named the server at every serve when all four corners were in
frame, and missed the near server at many serves when the near baseline corners fell outside
it. The eval reports partner identity per framing, and a team's serve stats ship by framing
and the end it serves from (`dinkdata.stats.serve_ends`, #215). Framing comes from `camera.json`
alone: the four corners are projected with `court_to_image` and checked against `image_size`, so
it needs no field of its own.

`court_to_image` returns NaN for a point behind the camera or past `max_radius`, where radial
distortion stops growing and folds far points back into the image. Such a corner is out of
frame, even though its folded pixel can land inside the image.
"""

from typing import Literal

import numpy as np

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.court.floor import court_to_image
from dinkdata.court.zones import LENGTH, WIDTH

Framing = Literal["all_corners", "corners_cut"]
FRAMINGS: tuple[Framing, ...] = ("all_corners", "corners_cut")

COURT_CORNERS = np.array([[0.0, 0.0], [WIDTH, 0.0], [WIDTH, LENGTH], [0.0, LENGTH]])
"""The far left, far right, near right and near left corners, in court feet (docs/COURT.md)."""


def all_corners_in_frame(camera: CameraCalibration) -> bool:
    """Whether all four court corners project inside the calibrated image. A corner on the
    image's edge counts as in."""
    size = camera.image_size
    pixels = court_to_image(camera, COURT_CORNERS, video_size=(size.width, size.height))
    if not np.isfinite(pixels).all():
        return False
    x, y = pixels[:, 0], pixels[:, 1]
    return bool(((x >= 0) & (x <= size.width) & (y >= 0) & (y <= size.height)).all())


def framing(camera: CameraCalibration) -> Framing:
    """`all_corners` when all four court corners are in frame, otherwise `corners_cut`."""
    return "all_corners" if all_corners_in_frame(camera) else "corners_cut"
