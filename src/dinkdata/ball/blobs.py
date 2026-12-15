"""Ball-sized moving blobs in one frame (DESIGN 6.5, the rule-based tracker).

A pixel counts when it differs from the empty court. Joined pixels make a blob, and a blob
stays when it is the size a ball can be there, is round or a straight streak, and changed since
the frame before. A player is one large blob, so a ball beside them is found, and a ball in
front of or behind them isn't. A blob that is only a darker floor is a shadow and is dropped.

Differences are in grey levels, 0 to 255, so they don't depend on the video's size. Every length
is in ball widths, from `view`.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from dinkdata.ball.view import BallView

DIFFERENCE = 22
"""Grey levels a pixel must differ by, in its most changed colour channel."""
MOVED_SHARE = 0.25
"""The share of a blob's pixels that must have changed since the frame before. A person's slow
head or arm changes only along its edges."""
WIDTHS = (0.5, 1.8)
"""A blob's width against the smallest and the largest ball there. The threshold trims a faint
ball, and compression smears a bright one."""
STREAK = 8.0
"""The longest blob, in ball widths. A 90 ft/s ball crosses 6 widths in a 1/60 s exposure."""
SOLID = 0.6
"""The share of its ellipse a blob must fill."""
SHADOW_TINT = 0.35
"""The largest change of colour in a shadow, as a share of how much darker it is. Video stores
colour at half the resolution, so a small shadow's colour is a little off."""


@dataclass(frozen=True)
class Blobs:
    """One frame's candidate balls."""

    xy: np.ndarray
    """(N, 2) centres in pixels, where (0, 0) is the image's corner (dinkdata.court.floor)."""
    size: np.ndarray
    """(N,) the ball's width there in pixels: the blob's own, kept inside the view's limits."""
    contrast: np.ndarray
    """(N,) mean difference from the empty court, in grey levels."""

    def __len__(self) -> int:
        return len(self.xy)


def find_blobs(
    image: np.ndarray, background: np.ndarray, previous: np.ndarray, view: BallView
) -> Blobs:
    """The blobs in `image` that could be our ball. All three pictures are RGB uint8."""
    difference = cv2.bitwise_and(_most_changed(image, background), view.mask)
    _, found = cv2.threshold(difference, DIFFERENCE, 255, cv2.THRESH_BINARY)
    _, labels, stats, centres = cv2.connectedComponentsWithStats(found, connectivity=8)
    smallest, largest = view.sizes(np.nan_to_num(centres))
    area = stats[:, cv2.CC_STAT_AREA]
    side = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    with np.errstate(invalid="ignore"):
        fits = (
            (area >= np.pi / 4 * (WIDTHS[0] * smallest) ** 2)
            & (side <= STREAK * largest)
            & (area <= STREAK * WIDTHS[1] * largest**2)
        )
    fits[0] = False  # the label of everything that isn't in a blob
    kept = []
    for label in np.flatnonzero(fits):
        x, y, w, h = stats[label, :4]
        box = np.s_[y : y + h, x : x + w]
        inside = labels[box] == label
        blob = _measure(inside, difference[box], smallest[label], largest[label])
        if blob is None or _is_shadow(image[box][inside], background[box][inside]):
            continue
        moved = _most_changed(image[box], previous[box])[inside] > DIFFERENCE
        if moved.mean() >= MOVED_SHARE:
            centre_x, centre_y, size, contrast = blob
            kept.append((x + centre_x, y + centre_y, size, contrast))
    values = np.array(kept, dtype=float).reshape(-1, 4)
    return Blobs(values[:, :2], values[:, 2], values[:, 3])


def _most_changed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Each pixel's difference in the colour channel that changed most."""
    red, green, blue = cv2.split(cv2.absdiff(a, b))
    return cv2.max(cv2.max(red, green), blue)


def _measure(
    inside: np.ndarray, difference: np.ndarray, smallest: float, largest: float
) -> tuple[float, float, float, float] | None:
    """A blob's centre in its box, the ball's width and its contrast. None for the wrong shape.

    The widths come from the second moments: an even ellipse is 4 standard deviations across.
    """
    rows, columns = np.nonzero(inside)
    weight = difference[rows, columns].astype(float)
    centre_x = float(np.average(columns, weights=weight)) + 0.5
    centre_y = float(np.average(rows, weights=weight)) + 0.5
    # A pixel is itself 1 wide, which adds 1/12 to the variance of its centres.
    spread = np.cov(columns, rows, bias=True) + np.eye(2) / 12
    narrow, wide = 4 * np.sqrt(np.linalg.eigvalsh(spread))
    if not WIDTHS[0] * smallest <= narrow <= WIDTHS[1] * largest or wide > STREAK * narrow:
        return None
    if len(rows) < SOLID * np.pi / 4 * narrow * wide:
        return None
    return centre_x, centre_y, float(np.clip(narrow, smallest, largest)), float(weight.mean())


def _is_shadow(blob: np.ndarray, floor: np.ndarray) -> bool:
    """Whether the blob is the floor with less light on it: the same colour, only darker."""
    seen, empty = blob.mean(axis=0), floor.mean(axis=0)
    light = float(seen @ empty / max(empty @ empty, 1.0))
    tint = float(np.abs(seen - light * empty).max())
    return light < 1 and tint <= SHADOW_TINT * (1 - light) * float(empty.max())
