"""A small MP4 that Chrome can play, for the studio's browser tests (no real footage).

The other test clips are MPEG-4 Part 2, which Chrome refuses, so this one is H.264, like
PickleCam's recordings. It drops the same camera frames as the gappy clip, so a page that made up
its own times would save the wrong ones.

Two marker squares let a test find the picture inside a screenshot of the page, whatever the
page's layout. Four standing figures, each in its own colour, stand in for the players.

Usage: uv run python tests/fixtures/make_browser_clip.py out/clip.mp4
"""

import sys
from pathlib import Path

import av
import numpy as np

from tests.fixtures.make_gappy_clip import CAMERA_FRAMES, KEPT, TICKS, TIME_BASE, camera_t

WIDTH, HEIGHT = 320, 180
DURATION = camera_t(CAMERA_FRAMES)
COURT = (60, 120, 60)
MARKER_HALF = 6
MARKERS = {(16, 164): (0, 0, 255), (304, 60): (255, 0, 0)}
"""The centre of each marker square, in video pixels, and its RGB colour. Neither is at the
top left, where the pages show their hints."""

PLAYER_WIDTH, PLAYER_HEIGHT = 30, 50
FEET = {"p1": (70, 160), "p2": (130, 160), "p3": (190, 90), "p4": (250, 90)}
"""The floor point midway between each figure's feet, in video pixels."""
PLAYER_COLOURS = {
    "p1": (240, 240, 60),
    "p2": (240, 130, 30),
    "p3": (150, 60, 200),
    "p4": (240, 240, 240),
}


def paint(index: int) -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), COURT, dtype=np.uint8)
    for (x, y), colour in MARKERS.items():
        image[y - MARKER_HALF : y + MARKER_HALF, x - MARKER_HALF : x + MARKER_HALF] = colour
    for player, (x, y) in FEET.items():
        half = PLAYER_WIDTH // 2
        image[y - PLAYER_HEIGHT : y, x - half : x + half] = PLAYER_COLOURS[player]
    # A ball that moves, so no two frames are the same picture.
    x = 40 + 4 * index
    image[20:26, x : x + 6] = (255, 255, 255)
    return image


def make_browser_clip(path: Path) -> Path:
    """Write the clip to `path` and return it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        stream.time_base = TIME_BASE
        stream.codec_context.time_base = TIME_BASE
        stream.options = {"g": "12", "preset": "veryfast"}
        for index, number in enumerate(KEPT):
            frame = av.VideoFrame.from_ndarray(paint(index), format="rgb24")
            frame.pts = number * TICKS
            frame.time_base = TIME_BASE
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    return path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(make_browser_clip(Path(sys.argv[1])))
