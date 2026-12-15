"""The median picture of a video: its background, with the players and the ball removed.

The per-pixel median of about 25 frames spread across the video. Calibrate mode shows it to
click on (`dinkdata.studio.calibrate`), and `dink run` compares the court lines with its paint
(`dinkdata.court.moved`).
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa

SAMPLES = 25
"""Frames in the median picture, spread evenly across the video."""


def sample_frames(count: int, samples: int = SAMPLES) -> list[int]:
    """`samples` frame indexes spread evenly from the first frame to the last, or every frame
    of a shorter video."""
    if count <= 0:
        raise ValueError("the video has no frames")
    return sorted({round(i) for i in np.linspace(0, count - 1, min(samples, count))})


def median_picture(video: Path, frames: pa.Table, indexes: Sequence[int]) -> np.ndarray:
    """The per-pixel median of the frames at `indexes`, as height x width x 3 RGB uint8.

    With an even count it takes the lower of the two middle values, so it stays uint8 and
    never needs a float copy of every frame.
    """
    from dinkdata.video.reader import VideoReader  # needs the cv extra

    with VideoReader(video, frames) as reader:
        stack = np.stack([reader[i].image for i in indexes])
    middle = (len(stack) - 1) // 2
    return np.partition(stack, middle, axis=0)[middle]
