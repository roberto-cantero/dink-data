"""What the events stage knows about the picture: how big the ball looks, the floor and the net.

With a calibration, a pixel maps to the floor, the ball's width comes from the camera's distance
to that floor point, and the net is the picture of its plane between the posts. Without one,
nothing maps to the floor, nothing is at the net, and the ball's width is a fraction of the
video's height. Only a bounce's pixel is a floor point (docs/COURT.md). The width of a ball in
the air is a scale for its motion, not a measurement.
"""

from dataclasses import dataclass

import numpy as np

from dinkdata.ball.view import BALL_FT, UNCALIBRATED_SIZES
from dinkdata.contracts.camera import CameraCalibration
from dinkdata.court.floor import VideoSize, court_to_image, feet_per_pixel, image_to_court, rotation
from dinkdata.court.zones import LENGTH, NET_Y, WIDTH

NET_HEIGHT_FT = 3.0
"""The net is 36 in high at the posts and 34 in at the centre (USA Pickleball rules)."""
MARGIN_FT = 10.0
"""A floor point farther than this outside the lines is treated as the court's centre."""
_NET_SAMPLES = 16


@dataclass(frozen=True)
class CourtView:
    camera: CameraCalibration | None
    video_size: VideoSize

    def to_court(self, xy: np.ndarray) -> np.ndarray:
        """Floor points in feet for (N, 2) pixels. NaN rows without a camera or off the floor."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if self.camera is None:
            return np.full_like(xy, np.nan)
        return image_to_court(self.camera, xy, video_size=self.video_size)

    def ball_width(self, xy: np.ndarray) -> np.ndarray:
        """The ball's width in pixels at each (x, y), as if it were on the floor there."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if self.camera is None:
            low, high = UNCALIBRATED_SIZES
            return np.full(len(xy), float(np.sqrt(low * high)) * self.video_size[1])
        floor = self.to_court(xy)
        off = ~np.isfinite(floor).all(axis=1)
        off |= (floor[:, 0] < -MARGIN_FT) | (floor[:, 0] > WIDTH + MARGIN_FT)
        off |= (floor[:, 1] < -MARGIN_FT) | (floor[:, 1] > LENGTH + MARGIN_FT)
        floor[off] = (WIDTH / 2, NET_Y)
        centre = -rotation(self.camera.rotation).T @ np.asarray(self.camera.translation)
        points = np.column_stack([floor, np.zeros(len(floor))])
        depth = np.linalg.norm(points - centre, axis=1)
        return self.camera.intrinsics.fx * BALL_FT / depth

    def feet_per_pixel(self, points: np.ndarray) -> np.ndarray:
        """The floor distance one pixel covers at each court point. NaN without a camera."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if self.camera is None:
            return np.full(len(points), np.nan)
        return feet_per_pixel(self.camera, points, video_size=self.video_size)

    def at_net(self, xy: np.ndarray) -> np.ndarray:
        """Whether each pixel is in the picture of the net, from the floor to its top, between
        the posts. All false without a camera."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if self.camera is None:
            return np.zeros(len(xy), bool)
        across = np.linspace(0.0, WIDTH, _NET_SAMPLES)
        outline = np.array(
            [(x, NET_Y, 0.0) for x in across] + [(x, NET_Y, NET_HEIGHT_FT) for x in across[::-1]]
        )
        polygon = court_to_image(self.camera, outline, video_size=self.video_size)
        if not np.isfinite(polygon).all():
            return np.zeros(len(xy), bool)
        return _inside(xy, polygon)


def _inside(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Even-odd test of each point against a closed polygon."""
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    x1, y1 = polygon[:, 0][None], polygon[:, 1][None]
    x2, y2 = np.roll(polygon[:, 0], -1)[None], np.roll(polygon[:, 1], -1)[None]
    crosses = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    return np.sum(crosses & (x < at), axis=1) % 2 == 1
