"""How big our ball can look at each pixel, and which pixels can show it.

With a calibration, each pixel's ray is cut to the space a ball in play can be in: the court
with a margin around it, from the floor up to a high lob. The nearest and farthest points of the
ray inside that space give the largest and smallest ball there. A ray that misses the space can
never show our ball, so those pixels are masked, with the overlays. A neighbour's court outside
the margin is masked the same way.

Without a calibration every pixel counts and the sizes are fractions of the video's height.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.court.floor import court_to_image, rotation, undistort
from dinkdata.court.zones import LENGTH, NET_Y, WIDTH

BALL_FT = 0.244
"""A pickleball is 2.87 to 2.97 in across (USA Pickleball equipment standards)."""
MARGIN_FT = 10.0
"""How far outside the lines a ball in play is followed."""
CEILING_FT = 25.0
"""The highest lob that is followed."""
NET_SIDE_FT = 3.0
NET_CEILING_FT = 15.0
"""A ball crosses our net up to this far outside the posts and this high."""
UNCALIBRATED_SIZES = (0.0025, 0.025)
"""The ball's smallest and largest width as fractions of the video's height."""
STEP_PX = 8
"""The size maps hold one value for each block of this many pixels, only to save time."""

VideoSize = tuple[int, int]


@dataclass(frozen=True)
class BallView:
    """The ball's size limits and the mask for one camera."""

    smallest: np.ndarray
    """The smallest ball width in pixels, one value for each STEP_PX block."""
    largest: np.ndarray
    mask: np.ndarray
    """Height x width, uint8, 255 where our ball can be."""
    net: np.ndarray | None
    """The polygon above our net that a ball crossing it passes through. None when unknown."""

    @property
    def video_size(self) -> VideoSize:
        return self.mask.shape[1], self.mask.shape[0]

    def sizes(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The smallest and largest ball width at each (x, y), in pixels."""
        rows = (xy[:, 1] // STEP_PX).astype(int).clip(0, self.smallest.shape[0] - 1)
        columns = (xy[:, 0] // STEP_PX).astype(int).clip(0, self.smallest.shape[1] - 1)
        return self.smallest[rows, columns], self.largest[rows, columns]

    def over_net(self, xy: np.ndarray) -> bool:
        """Whether any (x, y) is in the picture of the space above our net."""
        if self.net is None:
            return True
        outline = self.net.astype(np.float32)
        return any(cv2.pointPolygonTest(outline, (float(x), float(y)), False) >= 0 for x, y in xy)


def ball_view(camera: CameraCalibration | None, video_size: VideoSize) -> BallView:
    """The view of a video of `video_size`. Raises when the calibration is for another size."""
    width, height = video_size
    blocks = (-(-height // STEP_PX), -(-width // STEP_PX))
    if camera is None:
        low, high = (f * height for f in UNCALIBRATED_SIZES)
        everywhere = np.full((height, width), 255, np.uint8)
        return BallView(np.full(blocks, low), np.full(blocks, high), everywhere, None)
    net = _net_polygon(camera, video_size)
    rows, columns = np.mgrid[: blocks[0], : blocks[1]]
    centres = (np.column_stack([columns.ravel(), rows.ravel()]) + 0.5) * STEP_PX
    near, far = _depths(camera, centres)
    width_at_1_ft = camera.intrinsics.fx * BALL_FT
    smallest, largest = ((width_at_1_ft / d).reshape(blocks) for d in (far, near))
    seen = np.isfinite(smallest).astype(np.uint8) * 255
    seen = np.kron(seen, np.ones((STEP_PX, STEP_PX), np.uint8))[:height, :width].copy()
    for polygon in camera.overlay_masks:
        cv2.fillPoly(seen, [np.round(polygon).astype(np.int32)], (0,))
    return BallView(smallest, largest, seen, net)


def _depths(camera: CameraCalibration, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The camera depth, in feet, where each pixel's ray enters and leaves the space a ball in
    play can be in. NaN for a ray that misses it."""
    i = camera.intrinsics
    ideal = undistort(camera, (pixels - [i.cx, i.cy]) / [i.fx, i.fy])
    rot = rotation(camera.rotation)
    rays = np.column_stack([ideal, np.ones(len(ideal))]) @ rot  # court feet for 1 ft of depth
    centre = -rot.T @ np.asarray(camera.translation)
    low = np.array([-MARGIN_FT, -MARGIN_FT, -CEILING_FT])  # court z points into the floor
    high = np.array([WIDTH + MARGIN_FT, LENGTH + MARGIN_FT, 0.0])
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (low - centre) / rays, (high - centre) / rays
    enter = np.maximum(np.minimum(a, b).max(axis=1), camera_clearance(camera))
    leave = np.maximum(a, b).min(axis=1)
    missed = ~(leave > enter)
    return np.where(missed, np.nan, enter), np.where(missed, np.nan, leave)


def camera_clearance(camera: CameraCalibration) -> float:
    """The smallest depth to consider, in feet: half the distance to the nearest court point.
    A camera inside the margin would otherwise allow a ball of any size."""
    centre = -rotation(camera.rotation).T @ np.asarray(camera.translation)
    nearest = np.array([np.clip(centre[0], 0, WIDTH), np.clip(centre[1], 0, LENGTH), 0.0])
    return float(np.linalg.norm(centre - nearest)) / 2


def _net_polygon(camera: CameraCalibration, video_size: VideoSize) -> np.ndarray | None:
    """The image of the space above our net, floor to ceiling, as an (N, 2) polygon."""
    across = np.linspace(-NET_SIDE_FT, WIDTH + NET_SIDE_FT, 16)
    up = np.linspace(0.0, NET_CEILING_FT, 8)
    edges = [
        *((x, 0.0) for x in across),
        *((across[-1], h) for h in up),
        *((x, NET_CEILING_FT) for x in across[::-1]),
        *((across[0], h) for h in up[::-1]),
    ]
    points = np.array([(x, NET_Y, h) for x, h in edges])
    image = court_to_image(camera, points, video_size=video_size)
    image = image[np.isfinite(image).all(axis=1)]
    return image if len(image) >= 3 else None
