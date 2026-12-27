"""A small MP4 that Chrome can play, for the studio's browser tests (no real footage).

The other test clips are MPEG-4 Part 2, which Chrome refuses, so this one is H.264, like
PickleCam's recordings. It drops two camera frames near the start, so for every frame after them a
time worked out from the frame's index is wrong.

Two marker squares let a test find the picture inside a screenshot of the page, whatever the
page's layout. A ball moves the same distance every frame, so its place says which frame is on
screen. Four standing figures, each in its own colour, stand in for the players.

PickleCam's recordings can put their first picture later than 0 on the file's own clock, which is
the one a browser's `currentTime` counts on. `first_camera_frame` makes such a clip.

Usage: uv run python tests/fixtures/make_browser_clip.py out/clip.mp4
"""

import sys
from pathlib import Path

import numpy as np

from tests.fixtures.make_gappy_clip import CAMERA_FRAMES, camera_t, write_clip

WIDTH, HEIGHT = 320, 180
DURATION = camera_t(CAMERA_FRAMES)
CUT = (2, 3)
KEPT = [n for n in range(CAMERA_FRAMES) if n not in CUT]
"""The camera frame number of every frame in the clip."""
COURT = (60, 120, 60)
MARKER_HALF = 6
MARKERS = {(16, 164): (0, 0, 255), (304, 60): (255, 0, 0)}
"""The centre of each marker square, in video pixels, and its RGB colour. Neither is at the
top left, where the pages show their hints."""

BALL_COLOUR = (0, 255, 255)
BALL_HALF = 4
BALL_START, BALL_STEP = 40, 4
"""The ball's centre in the first frame, and how far right it moves each frame."""

PLAYER_WIDTH, PLAYER_HEIGHT = 30, 50
FLOOR_POINTS = {"p1": (70, 160), "p2": (130, 160), "p3": (190, 90), "p4": (250, 90)}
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
    for player, (x, y) in FLOOR_POINTS.items():
        half = PLAYER_WIDTH // 2
        image[y - PLAYER_HEIGHT : y, x - half : x + half] = PLAYER_COLOURS[player]
    x = BALL_START + BALL_STEP * index
    image[28 - BALL_HALF : 28 + BALL_HALF, x - BALL_HALF : x + BALL_HALF] = BALL_COLOUR
    return image


def make_browser_clip(path: Path, first_camera_frame: int = 0) -> Path:
    """Write the clip to `path` and return it. Its first picture is at the time of camera frame
    `first_camera_frame` on the file's own clock, which changes no frame's contract time."""
    pictures = [(first_camera_frame + number, paint(index)) for index, number in enumerate(KEPT)]
    return write_clip(path, pictures, "libx264", {"g": "12", "preset": "veryfast"})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(make_browser_clip(Path(sys.argv[1])))
