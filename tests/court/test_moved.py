"""The camera-moved check on drawn courts. No real footage.

A "moved" camera here is a real change of pose or a shift of the whole picture.
"""

import numpy as np
import pytest

from dinkdata.court.floor import court_to_image
from dinkdata.court.moved import _paint_offsets, _Samples, check_lines
from tests.court.cameras import SETUPS
from tests.court.drawn import camera, draw, mostly_hidden, shifted, size


@pytest.mark.parametrize("setup", SETUPS)
def test_a_camera_that_stayed_put_is_ok(setup):
    check = check_lines(camera(setup), draw(setup))
    assert check.verdict == "ok"
    assert check.found > 0.9
    assert check.on_lines > 0.95
    assert check.shift_px is not None and check.shift_px < 0.7


@pytest.mark.parametrize("setup", SETUPS)
@pytest.mark.parametrize(("dx", "dy"), [(4, 0), (-4, 0), (0, 4), (0, -4), (3, 3)])
def test_a_small_shift_is_flagged_and_measured(setup, dx, dy):
    """4 px at 540p is 8 px at 1080p, in directions that leave some of the lines on paint."""
    check = check_lines(camera(setup), shifted(draw(setup), dx, dy))
    assert check.verdict == "moved"
    assert check.shift_px == pytest.approx(np.hypot(dx, dy), abs=0.7)


def test_a_large_shift_is_flagged():
    assert check_lines(camera("dtl_high"), shifted(draw("dtl_high"), 10, -6)).verdict == "moved"


@pytest.mark.parametrize(
    ("setup", "dx", "dy"), [("dtl_low", 0, 20), ("dtl_high", 0, 40), ("dtl_high", 30, 30)]
)
def test_a_shift_past_the_search_distance_is_flagged(setup, dx, dy):
    """The search reaches 12 px at 540p, so it finds little of the paint and no real shift."""
    check = check_lines(camera(setup), shifted(draw(setup), dx, dy))
    assert check.verdict == "moved"
    assert check.found < 0.2
    assert check.shift_px is None


@pytest.mark.parametrize(("setup", "other"), [("dtl_high", "dtl_low"), ("diagonal", "dtl_high")])
def test_another_cameras_picture_is_flagged(setup, other):
    assert check_lines(camera(other), draw(setup)).verdict == "moved"


def test_the_threshold_scales_with_the_image():
    """3 px is under the limit at 1080p and over it at 540p."""
    half, full = camera("dtl_high"), camera("dtl_high", scale=1.0)
    assert check_lines(full, shifted(draw("dtl_high", 1.0), 3, 0)).verdict == "ok"
    assert check_lines(half, shifted(draw("dtl_high"), 3, 0)).verdict == "moved"


def test_no_paint_is_flagged():
    """It can't be told apart from a large move, and every good game shows much more paint."""
    blank = np.full((540, 960, 3), 90, np.uint8)
    for picture in (draw("dtl_high", paint=None), blank):
        check = check_lines(camera("dtl_high"), picture)
        assert (check.verdict, check.shift_px) == ("moved", None)
    assert (check.found, check.on_lines) == (0.0, 0.0)


def test_some_paint_on_the_lines_means_cant_tell():
    """A wrong camera can match a few lines, so paint at under half the points isn't enough."""
    check = check_lines(camera("dtl_high"), mostly_hidden(draw("dtl_high")))
    assert check.verdict == "cant_tell"
    assert 0.2 <= check.found < 0.5


def test_a_camera_that_sees_no_near_line_means_cant_tell():
    cam = camera("dtl_high")
    away = cam.model_copy(update={"translation": (500.0, 0.0, 30.0)})
    check = check_lines(away, draw("dtl_high"))
    assert (check.verdict, check.samples) == ("cant_tell", 0)


def test_half_the_lines_hidden_still_finds_a_shift():
    """Bags, a referee chair or worn paint can hide part of the court."""
    cam = camera("dtl_high")
    for picture, verdict in ((draw("dtl_high"), "ok"), (shifted(draw("dtl_high"), 5, 0), "moved")):
        covered = picture.copy()
        covered[400:, :480] = 100
        assert check_lines(cam, covered).verdict == verdict


@pytest.mark.parametrize(
    ("floor", "paint"),
    [((60, 90, 160), (210, 60, 115)), ((190, 150, 110), (130, 190, 210)), ((120,) * 3, (40,) * 3)],
    ids=["pink on blue", "cyan on tan", "dark on grey"],
)
def test_lines_of_any_colour(floor, paint):
    picture = draw("dtl_high", floor=floor, paint=paint)
    assert check_lines(camera("dtl_high"), picture).verdict == "ok"
    assert check_lines(camera("dtl_high"), shifted(picture, 5, 0)).verdict == "moved"


def test_the_net_and_everything_behind_it_is_ignored():
    """The far lines are seen through the net, whose white tape looks like paint."""
    cam = camera("dtl_low")
    picture = draw("dtl_low").copy()
    net = court_to_image(cam, np.array([[10.0, 22.0]]), video_size=size(cam))[0, 1]
    picture[: int(net) - 4] = np.random.default_rng(1).integers(0, 255, (int(net) - 4, 960, 3))
    assert check_lines(cam, picture).verdict == "ok"


@pytest.mark.parametrize("edge", ["left", "right"])
def test_paint_beside_the_edge_of_the_picture_is_found(edge):
    """A sideline often leaves the picture at a low angle, so its profile is cut off there."""
    picture = np.full((540, 960, 3), 90, np.uint8)
    x = 12 if edge == "left" else 948
    picture[:, x - 2 : x + 2] = 220
    points = np.column_stack([np.full(5, float(x)), np.linspace(100, 400, 5)])
    for direction in (1.0, -1.0):
        normals = np.tile([direction, 0.0], (5, 1))
        offsets = _paint_offsets(picture, _Samples(points, normals, np.full(5, 4.0)), px=0.5)
        assert np.abs(offsets).max() <= 0.5


def test_logo_boxes_are_ignored():
    cam = camera("dtl_high")
    corner = court_to_image(cam, np.array([[0.0, 44.0]]), video_size=size(cam))[0]
    x, y = int(corner[0]), int(corner[1])
    box = (max(x - 40, 0), y - 60, x + 120, min(y + 30, 540))
    masked = cam.model_copy(
        update={
            "overlay_masks": [
                [(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])]
            ]
        }
    )
    picture = draw("dtl_high").copy()
    picture[box[1] : box[3], box[0] : box[2]] = (255, 0, 255)
    with_logo, without = check_lines(masked, picture), check_lines(masked, draw("dtl_high"))
    assert with_logo == without
    assert with_logo.samples < check_lines(cam, picture).samples


def test_a_picture_of_another_size_is_refused():
    with pytest.raises(ValueError, match="1920x1080 but camera"):
        check_lines(camera("dtl_low"), draw("dtl_low", 1.0))


def test_the_message_says_what_to_do():
    cam = camera("dtl_high")
    moved = check_lines(cam, shifted(draw("dtl_high"), 5, 0)).message(cam)
    assert "CAMERA MOVED?" in moved and f"{cam.camera_id} v{cam.version}" in moved
    assert "dink assign-camera" in moved and "new calibration" in moved
    ok = check_lines(cam, draw("dtl_high")).message(cam)
    assert "sits on the painted lines" in ok
    far = check_lines(cam, shifted(draw("dtl_high"), 0, 40)).message(cam)
    assert "CAMERA MOVED?" in far and "almost no paint" in far and "hidden" in far
    unsure = check_lines(cam, mostly_hidden(draw("dtl_high"))).message(cam)
    assert "can't tell" in unsure and "may have moved" in unsure
