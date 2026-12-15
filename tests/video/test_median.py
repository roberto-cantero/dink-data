"""The median picture: frames spread across a video, and their per-pixel median."""

import numpy as np
import pytest

from dinkdata.video.median import SAMPLES, median_picture, sample_frames
from dinkdata.video.reader import VideoReader
from tests.video.test_reader import frames_table


@pytest.mark.parametrize(
    ("count", "expected"), [(1, [0]), (3, [0, 1, 2]), (49, list(range(0, 49, 2)))]
)
def test_sampled_frames_spread_from_first_to_last(count, expected):
    assert sample_frames(count) == expected


def test_a_long_video_gives_the_usual_number_of_frames():
    assert len(sample_frames(10_000)) == SAMPLES


def test_a_video_without_frames_is_refused():
    with pytest.raises(ValueError, match="no frames"):
        sample_frames(0)


def test_an_even_count_takes_the_lower_middle_value(gappy_clip):
    with VideoReader(gappy_clip) as video:
        table = frames_table([float(t) for t in video.times])
        images = np.sort(np.stack([video[i].image for i in (0, 1, 4, 7)]), axis=0)
    picture = median_picture(gappy_clip, table, (0, 1, 4, 7))
    assert picture.dtype == np.uint8
    assert np.array_equal(picture, images[1])
