"""The court crop the trained ball tracker sees (DESIGN 6.5 step 1).

The crop is the smallest box around every pixel that can show our ball (`view`), widened to the
model's shape where the video has room, so the picture isn't stretched. Pixels that can't show
our ball, such as overlays and the ceiling above a lob, are black.

Positions are in pixels where (0, 0) is the image's corner, as in `dinkdata.court.floor`, in the
video and in the crop.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from dinkdata.ball.view import BallView


@dataclass(frozen=True)
class CourtCrop:
    box: tuple[int, int, int, int]
    """left, top, right, bottom in video pixels."""
    mask: np.ndarray
    """Crop height x width, bool, true where our ball can be."""

    @property
    def scale(self) -> np.ndarray:
        """Crop pixels in one video pixel, across and down."""
        left, top, right, bottom = self.box
        height, width = self.mask.shape
        return np.array([width / (right - left), height / (bottom - top)])

    def picture(self, image: np.ndarray) -> np.ndarray:
        """The crop of a video frame: crop height x width x 3, uint8."""
        left, top, right, bottom = self.box
        height, width = self.mask.shape
        shrinks = right - left >= width
        small = cv2.resize(
            image[top:bottom, left:right],
            (width, height),
            interpolation=cv2.INTER_AREA if shrinks else cv2.INTER_LINEAR,
        )
        small[~self.mask] = 0
        return small

    def to_crop(self, xy: np.ndarray) -> np.ndarray:
        return (xy - np.array(self.box[:2])) * self.scale

    def to_video(self, xy: np.ndarray) -> np.ndarray:
        return xy / self.scale + np.array(self.box[:2])

    def shows(self, xy: np.ndarray) -> np.ndarray:
        """Whether each (x, y) of the crop is inside it and not blacked out."""
        height, width = self.mask.shape
        column, row = np.floor(np.nan_to_num(xy, nan=-1.0)).astype(int).T
        inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
        inside[inside] = self.mask[row[inside], column[inside]]
        return inside


def court_crop(view: BallView, width: int, height: int) -> CourtCrop:
    """The crop of `view`'s video at the model's `width` and `height`."""
    video_width, video_height = view.video_size
    columns, rows = (np.flatnonzero(view.mask.any(axis=axis)) for axis in (0, 1))
    if not len(columns):  # an overlay hides everything, so the crop is all black
        columns, rows = np.array([0, video_width - 1]), np.array([0, video_height - 1])
    across, down = columns[-1] + 1 - columns[0], rows[-1] + 1 - rows[0]
    left, right = _span(columns[0], columns[-1] + 1, down * width / height, video_width)
    top, bottom = _span(rows[0], rows[-1] + 1, across * height / width, video_height)
    mask = cv2.resize(
        view.mask[top:bottom, left:right], (width, height), interpolation=cv2.INTER_NEAREST
    )
    return CourtCrop((left, top, right, bottom), mask > 0)


def _span(start: int, end: int, wanted: float, limit: int) -> tuple[int, int]:
    """start to end, widened evenly to `wanted` pixels and moved to stay inside 0 to `limit`."""
    size = min(limit, max(int(end - start), round(wanted)))
    first = min(max(0, int(start + end - size) // 2), limit - size)
    return first, first + size
