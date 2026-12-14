"""The background stage: one median image per 2-minute window, with its start and end time."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from dinkdata.ball.background import read_backgrounds, run_background
from tests.ball.clips import frame_table, quiet

WIDTH, HEIGHT = 64, 48


def floor(grey: int) -> np.ndarray:
    return np.full((HEIGHT, WIDTH, 3), (grey, grey + 20, grey), np.uint8)


def write_video(path: Path, seconds: float, *, fps: int = 2) -> Path:
    """A dot that moves every frame, over a floor that gets brighter after 2 minutes."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (WIDTH, HEIGHT))
    for i in range(round(seconds * fps)):
        image = floor(60 if i / fps < 120 else 120)
        cv2.circle(image, (8 + (i * 5) % 48, 10 + (i * 3) % 28), 4, (255, 255, 255), -1)
        writer.write(image)
    writer.release()
    return path


def test_each_2_minute_window_has_a_background_without_the_moving_dot(tmp_path):
    video = write_video(tmp_path / "v.mp4", 240)
    run_background(video, frame_table(video), tmp_path / "out", log=quiet)
    first, second = read_backgrounds(tmp_path / "out")
    assert (first.start_t, first.end_t) == (0, 120)
    assert (second.start_t, second.end_t) == (120, pytest.approx(239.5, abs=0.001))
    for window, grey in ((first, 60), (second, 120)):
        assert np.abs(window.image().astype(int) - floor(grey)).max() <= 6


def test_a_short_tail_joins_the_window_before_it(tmp_path):
    """A few seconds of video can't show the floor behind a player who stands still."""
    video = write_video(tmp_path / "v.mp4", 130)
    run_background(video, frame_table(video), tmp_path / "out", log=quiet)
    (only,) = read_backgrounds(tmp_path / "out")
    assert (only.start_t, only.end_t) == (0, pytest.approx(129.5, abs=0.001))


def test_running_again_leaves_no_image_of_an_earlier_run(tmp_path):
    out = tmp_path / "out"
    for seconds in (240, 30):
        video = write_video(tmp_path / f"v{seconds}.mp4", seconds)
        run_background(video, frame_table(video), out, log=quiet)
    assert len(read_backgrounds(out)) == 1


def test_a_folder_without_backgrounds_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no background"):
        read_backgrounds(tmp_path)


def test_a_video_without_frames_is_an_error_that_names_it(tmp_path):
    video = write_video(tmp_path / "v.mp4", 2)
    with pytest.raises(ValueError, match=r"v\.mp4 has no frames"):
        run_background(video, frame_table(video).slice(0, 0), tmp_path / "out", log=quiet)
