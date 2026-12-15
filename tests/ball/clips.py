"""Drawn clips for the ball tests, with their frame tables. No real footage."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow as pa

from dinkdata.contracts.frames import FRAMES, FrameRow
from dinkdata.video.reader import VideoReader


def quiet(_: str) -> None:
    pass


def frame_table(video: Path) -> pa.Table:
    """The clip's frames.parquet table, from its own timestamps."""
    with VideoReader(video) as reader:
        return FRAMES.table(
            [
                FrameRow(frame=i, t=float(t), dropped_before=0, duplicate=False)
                for i, t in enumerate(reader.times)
            ]
        )


WIDTH, HEIGHT = 640, 360
FPS = 30
TICKS = 512
TIME_BASE = Fraction(1, FPS * TICKS)


@dataclass(frozen=True)
class Shot:
    """A ball's flight in image pixels: position at `start`, velocity and a constant pull down."""

    start: float
    end: float
    x: float
    y: float
    vx: float
    vy: float
    g: float = 400.0
    radius: float = 3.0

    def at(self, t: float) -> tuple[float, float] | None:
        if not self.start <= t < self.end:
            return None
        s = t - self.start
        return self.x + self.vx * s, self.y + self.vy * s + self.g * s * s / 2


def floor(width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    """An empty blue court with a white line and a little texture."""
    image = np.full((height, width, 3), (40, 110, 180), np.uint8)
    cv2.line(image, (0, height * 2 // 3), (width, height * 2 // 3), (235, 235, 235), 3)
    noise = np.random.default_rng(0).integers(-4, 5, (height, width, 1))
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def dot(image: np.ndarray, x: float, y: float, radius: float, colour: tuple[int, int, int]) -> None:
    """A disc centred on (x, y), where (0, 0) is the corner of the corner pixel."""
    bits = 4
    centre = (round((x - 0.5) * 2**bits), round((y - 0.5) * 2**bits))
    cv2.circle(image, centre, round(radius * 2**bits), colour, -1, cv2.LINE_AA, bits)


def write_clip(
    path: Path, seconds: float, draw: Callable[[np.ndarray, float], None], cut: Sequence[int] = ()
) -> Path:
    """`draw` paints the picture at time t over the floor. The camera frames in `cut` are left
    out, which leaves gaps in the timestamps."""
    empty = floor()
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        stream.time_base = TIME_BASE
        stream.codec_context.time_base = TIME_BASE
        stream.bit_rate = 8_000_000
        for number in range(round(seconds * FPS)):
            if number in cut:
                continue
            image = empty.copy()
            draw(image, number * TICKS * float(TIME_BASE))
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = number * TICKS
            frame.time_base = TIME_BASE
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    return path
