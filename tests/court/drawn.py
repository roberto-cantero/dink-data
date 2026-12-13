"""Drawn courts for the camera-moved check and the runs that use it. No real footage.

A picture is drawn by mapping every pixel to the floor with one calibration, so a test can
compare it with that calibration or another.
"""

from functools import cache

import numpy as np

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.court.floor import image_to_court
from tests.court.cameras import BARREL, HEIGHT, SETUPS, WIDTH, looking_at

LINE_FT = 2 / 12
FLOOR = (70, 110, 90)
PAINT = (225, 225, 220)
AROUND = (120, 120, 125)
"""The floor outside the court, a different colour from the court as at most venues."""
Colour = tuple[int, int, int]


def camera(setup: str, scale: float = 0.5) -> CameraCalibration:
    """A synthetic camera, at 960x540 unless `scale` says otherwise, so drawing it is quick."""
    full = looking_at(**SETUPS[setup], **BARREL)
    i = full.intrinsics
    return full.model_copy(
        update={
            "image_size": full.image_size.model_copy(
                update={"width": round(WIDTH * scale), "height": round(HEIGHT * scale)}
            ),
            "intrinsics": i.model_copy(
                update={k: getattr(i, k) * scale for k in ("fx", "fy", "cx", "cy")}
            ),
        }
    )


def size(cam: CameraCalibration) -> tuple[int, int]:
    return cam.image_size.width, cam.image_size.height


def is_paint(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Whether floor points lie on a painted line, which is inside the area it bounds."""
    court = (x >= 0) & (x <= 20) & (y >= 0) & (y <= 44)
    w = LINE_FT
    across = (y <= w) | (y >= 44 - w) | ((y >= 15) & (y <= 15 + w)) | ((y >= 29 - w) & (y <= 29))
    along = (x <= w) | (x >= 20 - w) | ((np.abs(x - 10) <= w / 2) & ((y <= 15) | (y >= 29)))
    return court & (across | along)


@cache
def draw(
    setup: str, scale: float = 0.5, floor: Colour = FLOOR, paint: Colour | None = PAINT
) -> np.ndarray:
    """The court as the camera sees it, as RGB uint8, with a little noise. 2x2 samples a pixel
    soften the edges. With no `paint` the lines are missing."""
    cam = camera(setup, scale)
    w, h = size(cam)
    total = np.zeros((h, w, 3))
    for dx, dy in ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)):
        xs, ys = np.meshgrid(np.arange(w) + dx, np.arange(h) + dy)
        pixels = np.column_stack([xs.ravel(), ys.ravel()])
        x, y = image_to_court(cam, pixels, video_size=(w, h)).T
        with np.errstate(invalid="ignore"):
            inside = (x >= 0) & (x <= 20) & (y >= 0) & (y <= 44)
            colours = np.where(inside[:, None], floor, AROUND).astype(float)
            if paint is not None:
                colours[is_paint(x, y)] = paint
        total += colours.reshape(h, w, 3)
    noise = np.random.default_rng(0).normal(0, 2, total.shape)
    return np.clip(total / 4 + noise, 0, 255).astype(np.uint8)


def shifted(picture: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """The picture moved by whole pixels, with the edge repeated where nothing moved in."""
    h, w = picture.shape[:2]
    rows = np.clip(np.arange(h) - dy, 0, h - 1)
    columns = np.clip(np.arange(w) - dx, 0, w - 1)
    return picture[rows][:, columns]


def mostly_hidden(picture: np.ndarray) -> np.ndarray:
    """The picture with paint left at too few points to tell whether the camera moved."""
    covered = picture.copy()
    covered[:, :560] = 100
    return covered
