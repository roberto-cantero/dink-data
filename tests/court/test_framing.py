"""Whether all four court corners are in frame, on synthetic cameras (docs/COURT.md)."""

import numpy as np
import pytest

from dinkdata.court.floor import court_to_image, max_radius, rotation
from dinkdata.court.framing import COURT_CORNERS, all_corners_in_frame, framing
from tests.court.cameras import BARREL, HEIGHT, SETUPS, WIDTH, looking_at


@pytest.mark.parametrize(
    ("setup", "lens"),
    [("dtl_low", {}), ("dtl_low", BARREL), ("dtl_high", BARREL), ("diagonal", BARREL)],
)
def test_a_camera_back_from_the_court_sees_all_four_corners(setup, lens):
    camera = looking_at(**SETUPS[setup], **lens)
    assert all_corners_in_frame(camera)
    assert framing(camera) == "all_corners"


@pytest.mark.parametrize("setup", ["dtl_high", "diagonal"])
def test_a_near_corner_just_below_the_frame_is_cut(setup):
    # Without the barrel lens, these synthetic cameras put a near corner a few pixels low.
    camera = looking_at(**SETUPS[setup])
    pixels = court_to_image(camera, COURT_CORNERS, video_size=(WIDTH, HEIGHT))
    assert pixels[:, 1].max() > HEIGHT
    assert framing(camera) == "corners_cut"


def test_a_camera_close_to_the_near_baseline_cuts_the_near_corners():
    camera = looking_at(10.0, 46.0, 5.0, (10.0, 20.0))
    pixels = court_to_image(camera, COURT_CORNERS, video_size=(WIDTH, HEIGHT))
    assert (pixels[2:, 1] > HEIGHT).all(), "the near corners fall below the frame"
    assert not all_corners_in_frame(camera)
    assert framing(camera) == "corners_cut"


def test_a_corner_behind_the_camera_is_out_of_frame():
    # Standing on the near baseline and looking at the far one, the near corners are behind.
    camera = looking_at(10.0, 43.0, 5.0, (10.0, 0.0))
    assert not all_corners_in_frame(camera)


def test_a_corner_past_the_lens_fold_is_out_of_frame_even_when_it_folds_back_in():
    k1 = -0.063
    camera = looking_at(10.0, 46.0, 5.0, (10.0, 20.0), k1=k1)
    # Without the guard, the near corners' distortion would fold them back into the image.
    corners = np.c_[COURT_CORNERS, np.zeros(4)]
    cam = corners @ rotation(camera.rotation).T + np.asarray(camera.translation)
    ideal = cam[:, :2] / cam[:, 2:]
    r2 = (ideal**2).sum(axis=1, keepdims=True)
    assert (np.sqrt(r2[2:]) > max_radius(camera)).all()
    folded = ideal * (1 + k1 * r2) * camera.intrinsics.fx + [WIDTH / 2, HEIGHT / 2]
    assert ((folded[2:] > 0) & (folded[2:] < [WIDTH, HEIGHT])).all()
    assert not all_corners_in_frame(camera)


def test_a_corner_on_the_frame_edge_counts_as_in_frame():
    camera = looking_at(**SETUPS["dtl_low"])
    pixels = court_to_image(camera, COURT_CORNERS, video_size=(WIDTH, HEIGHT))
    tight = camera.model_copy(
        update={
            "image_size": camera.image_size.model_copy(
                update={"height": int(np.ceil(pixels[:, 1].max()))}
            )
        }
    )
    assert all_corners_in_frame(tight)
