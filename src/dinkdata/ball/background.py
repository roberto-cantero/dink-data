"""The background stage of `dink run` (DESIGN 6.4): the empty court in each 2-minute window.

One frame a second, and the median of each pixel over the window, so whatever moves is gone.
A new window starts every 2 minutes, because the light and the camera's exposure change. A last
window under half that length joins the one before it, since a few seconds can't show the floor
behind a player who stands still.

Each image is `backgrounds/{start}_{end}.png`. Start and end are the window's times in whole
milliseconds. A window starts where the one before it ends, and the last ends at the last frame.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa

from dinkdata.contracts.tables import column
from dinkdata.video.median import median_picture

WINDOW_S = 120.0
SAMPLE_S = 1.0
_NAME = re.compile(r"(\d+)_(\d+)\.png")


@dataclass(frozen=True)
class Background:
    """One window's image on disk."""

    start_t: float
    end_t: float
    path: Path

    def image(self) -> np.ndarray:
        """Height x width x 3, uint8 RGB."""
        image = cv2.imread(str(self.path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"{self.path.name} can't be read as an image")
        return image[:, :, ::-1].copy()


def run_background(
    video: Path, frames: pa.Table, folder: Path, *, log: Callable[[str], None] = print
) -> None:
    """Write one image per window of `video` into `folder`, replacing any that are there."""
    times = column(frames, "t")
    if not len(times):
        raise ValueError(f"{video.name} has no frames")
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    windows = _windows(float(times[-1]))
    for start, end in windows:
        image = _empty_court(video, frames, start, end)
        name = f"{round(start * 1000):08d}_{round(end * 1000):08d}.png"
        if not cv2.imwrite(str(folder / name), image[:, :, ::-1]):
            raise OSError(f"can't write {name}")
    log(f"background: {len(windows)} windows")


def empty_court(video: Path, frames: pa.Table, t: float) -> np.ndarray:
    """The image `run_background` writes for the window `t` falls in, for the trainer."""
    windows = _windows(float(column(frames, "t")[-1]))
    return _empty_court(video, frames, *next((w for w in windows if t < w[1]), windows[-1]))


def _empty_court(video: Path, frames: pa.Table, start: float, end: float) -> np.ndarray:
    times = column(frames, "t")
    wanted = np.arange(start, end, SAMPLE_S) if end > start else np.array([start])
    indexes = np.unique(np.searchsorted(times, wanted).clip(max=len(times) - 1))
    return median_picture(video, frames, [int(i) for i in indexes])


def _windows(last_t: float) -> list[tuple[float, float]]:
    count = max(1, int(last_t / WINDOW_S + 0.5))
    starts = [i * WINDOW_S for i in range(count)]
    return list(zip(starts, [*starts[1:], last_t], strict=True))


def read_backgrounds(folder: Path) -> list[Background]:
    """The windows in `folder`, in time order."""
    found = [
        Background(int(m.group(1)) / 1000, int(m.group(2)) / 1000, path)
        for path in folder.glob("*.png")
        if (m := _NAME.fullmatch(path.name))
    ]
    if not found:
        raise ValueError(f"{folder.name}/ holds no background image")
    return sorted(found, key=lambda b: b.start_t)


def background_at(backgrounds: Sequence[Background], t: float) -> Background:
    """The window `t` falls in. A time after the last window belongs to the last one."""
    return next((b for b in backgrounds if t < b.end_t), backgrounds[-1])
