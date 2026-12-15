"""The ball stage on drawn clips: the ball is found, and people, shadows and other balls aren't."""

from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pytest

from dinkdata.ball import REAL_DETECTION_CONF
from dinkdata.ball.background import run_background
from dinkdata.ball.track import run_ball
from dinkdata.contracts.ball import BALL
from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.tables import column
from dinkdata.court.floor import court_to_image
from tests.ball.clips import HEIGHT, WIDTH, Shot, dot, frame_table, quiet, write_clip
from tests.court.drawn import camera as drawn_camera

BALL_COLOUR = (215, 240, 40)
PERSON = (150, 40, 40)
RADIUS_PX = 10 * 360 / 1080
"""The eval's 10 px radius at 1080p, in this clip's pixels."""


def ball_rows(
    tmp_path: Path,
    draw: Callable[[np.ndarray, float], None],
    *,
    seconds: float = 4.0,
    cut: Sequence[int] = (),
    camera: CameraCalibration | None = None,
) -> pa.Table:
    video = write_clip(tmp_path / "clip.mp4", seconds, draw, cut)
    frames = frame_table(video)
    run_background(video, frames, tmp_path / "backgrounds", log=quiet)
    run_ball(video, frames, camera, tmp_path / "backgrounds", tmp_path / "ball.parquet", log=quiet)
    return BALL.read(tmp_path / "ball.parquet")


def errors(rows: pa.Table, shot: Shot) -> np.ndarray:
    """Pixels from the drawn ball on each frame of the shot, inf where the track has no ball."""
    found = zip(*(column(rows, c) for c in ("t", "x", "y", "visible")), strict=True)
    truth = [(shot.at(t), x, y, seen) for t, x, y, seen in found]
    return np.array(
        [np.hypot(x - p[0], y - p[1]) if seen else np.inf for p, x, y, seen in truth if p]
    )


def detected(rows: pa.Table) -> np.ndarray:
    """The frames with a real detection, as Marti's rally end rule counts them."""
    sure = column(rows, "conf") >= REAL_DETECTION_CONF
    return column(rows, "visible") & ~column(rows, "interpolated") & sure


def in_flight(rows: pa.Table, *shots: Shot) -> np.ndarray:
    return np.array([any(s.at(t) for s in shots) for t in column(rows, "t")])


LOB = Shot(start=1.0, end=2.6, x=60.0, y=250.0, vx=320.0, vy=-300.0)


def test_a_ball_on_a_parabola_is_found_beside_a_moving_person_across_a_dropped_frame(tmp_path):
    def draw(image: np.ndarray, t: float) -> None:
        left = round(80 + 60 * t)
        cv2.rectangle(image, (left, 230), (left + 45, 340), PERSON, -1)
        if at := LOB.at(t):
            dot(image, *at, LOB.radius, BALL_COLOUR)

    rows = ball_rows(tmp_path, draw, cut=(45, 46))
    found = errors(rows, LOB)
    assert (found <= RADIUS_PX).mean() >= 0.95
    assert np.median(found) < 1.0
    flying, real = in_flight(rows, LOB), detected(rows)
    assert not (column(rows, "visible") & ~flying).any()
    assert (real & flying).sum() >= 0.8 * flying.sum()


def test_one_row_per_frame_with_the_frames_times(tmp_path):
    rows = ball_rows(tmp_path, lambda image, t: None, seconds=1.0, cut=(7,))
    assert column(rows, "frame").tolist() == list(range(29))
    assert column(rows, "t")[7] > column(rows, "t")[6] + 0.06
    assert not column(rows, "visible").any()


def test_frames_where_something_hides_the_ball_are_filled_and_marked_interpolated(tmp_path):
    def draw(image: np.ndarray, t: float) -> None:
        if at := LOB.at(t):
            dot(image, *at, LOB.radius, BALL_COLOUR)
        cv2.rectangle(image, (255, 0), (320, 340), PERSON, -1)

    rows = ball_rows(tmp_path, draw)
    hidden = np.array([bool(p := LOB.at(t)) and 260 < p[0] < 315 for t in column(rows, "t")])
    assert hidden.sum() == 5
    assert column(rows, "interpolated")[hidden].all()
    assert (errors(rows, LOB) <= RADIUS_PX).mean() >= 0.95
    assert not column(rows, "interpolated")[~in_flight(rows, LOB)].any()


def test_a_bounce_keeps_its_sharp_corner(tmp_path):
    down = Shot(start=1.0, end=1.5, x=100.0, y=120.0, vx=300.0, vy=150.0)
    x, y = down.x + 150, down.y + 75 + 50
    up = Shot(start=1.5, end=2.3, x=x, y=y, vx=240.0, vy=-220.0)

    def draw(image: np.ndarray, t: float) -> None:
        if at := down.at(t) or up.at(t):
            dot(image, *at, down.radius, BALL_COLOUR)

    rows = ball_rows(tmp_path, draw)
    for shot in (down, up):
        assert (errors(rows, shot) <= RADIUS_PX).mean() >= 0.95


def test_a_resting_ball_a_rolling_ball_and_a_shadow_are_not_the_ball(tmp_path):
    def draw(image: np.ndarray, t: float) -> None:
        if t > 1:
            dot(image, 500, 200, 3, BALL_COLOUR)
        dot(image, 100 + 6 * t, 60, 3, BALL_COLOUR)
        shade = Shot(start=0.5, end=3.0, x=50, y=300, vx=180, vy=0, g=0).at(t)
        if shade:
            x, y = (round(v) for v in shade)
            patch = image[y - 3 : y + 4, x - 5 : x + 6]
            patch[:] = (patch * 0.6).astype(np.uint8)

    assert not column(ball_rows(tmp_path, draw), "visible").any()


def test_a_frame_lists_its_best_candidates_with_the_ball_first(tmp_path):
    """Four dots jump farther each frame than any ball flies, so none of them is a flight."""

    def draw(image: np.ndarray, t: float) -> None:
        for n in range(4):
            dot(image, 40 + 150 * n, (20, 180, 340)[round(t * 30) % 3], 3, BALL_COLOUR)
        if at := LOB.at(t):
            dot(image, *at, LOB.radius, BALL_COLOUR)

    rows = BALL.rows(ball_rows(tmp_path, draw))
    full = [r for r in rows if r.visible and not r.interpolated and len(r.peaks) == 3]
    assert len(full) >= 30
    for r in full:
        assert (r.x, r.y) == r.peaks[0][:2]
        assert r.peaks[0][2] > r.peaks[1][2]


CAMERA = drawn_camera("dtl_high", 1 / 3)
"""A synthetic camera for this clip's 640x360."""


def flight(start: tuple[float, ...], end: tuple[float, ...], t0: float, t1: float, bounce=0.0):
    """A court-feet path (x, y, height) from `start` at t0 to `end` at t1, in image pixels."""

    def at(t: float) -> tuple[float, float] | None:
        if not t0 <= t < t1:
            return None
        s = (t - t0) / (t1 - t0)
        x, y, h = (a + (b - a) * s for a, b in zip(start, end, strict=True))
        point = np.array([[x, y, h + 4 * bounce * s * (1 - s)]])
        px, py = court_to_image(CAMERA, point, video_size=(WIDTH, HEIGHT))[0]
        return float(px), float(py)

    return at


@pytest.mark.parametrize("wait", [0.2, 1.0])
def test_a_ball_that_never_crosses_our_net_is_dropped_and_ours_is_kept(tmp_path, wait):
    """Even when it starts right after our ball is gone."""
    ours = flight((14, 40, 3), (6, 6, 3), 0.5, 1.6, bounce=5)
    beside = flight((26, 43, 3), (26, 30, 3), 1.6 + wait, 2.5 + wait, bounce=2)

    def draw(image: np.ndarray, t: float) -> None:
        if at := ours(t) or beside(t):
            dot(image, *at, 2.0, BALL_COLOUR)

    for camera, kept in ((None, True), (CAMERA, False)):
        (folder := tmp_path / str(kept)).mkdir()
        rows = ball_rows(folder, draw, camera=camera)
        t, seen = column(rows, "t"), column(rows, "visible")
        assert seen[(t >= 0.5) & (t < 1.6)].mean() >= 0.9
        assert seen[t >= 1.65].any() == kept


def test_a_ball_shaped_thing_on_an_overlay_is_ignored(tmp_path):
    path = flight((14, 40, 3), (6, 6, 3), 0.5, 1.6, bounce=5)

    def draw(image: np.ndarray, t: float) -> None:
        if at := path(t):
            dot(image, *at, 2.5, BALL_COLOUR)

    logo = [(0.0, 0.0), (640.0, 0.0), (640.0, 360.0), (0.0, 360.0)]
    covered = CAMERA.model_copy(update={"overlay_masks": [logo]})
    assert not column(ball_rows(tmp_path, draw, camera=covered), "visible").any()


def test_a_calibration_for_another_video_size_is_refused(tmp_path):
    with pytest.raises(ValueError, match="calibrated at 960x540"):
        ball_rows(tmp_path, lambda image, t: None, seconds=0.5, camera=drawn_camera("dtl_high"))


def test_a_lob_that_leaves_the_picture_is_not_filled_in_above_it(tmp_path):
    lob = Shot(start=0.5, end=1.25, x=60.0, y=150.0, vx=250.0, vy=-903.0, g=2400.0)

    def draw(image: np.ndarray, t: float) -> None:
        if at := lob.at(t):
            dot(image, *at, lob.radius, BALL_COLOUR)

    rows = BALL.rows(ball_rows(tmp_path, draw))
    above = [r for r in rows if (at := lob.at(r.t)) and at[1] < -lob.radius]
    assert 3 <= len(above) <= 10
    assert not any(r.visible for r in above)
    assert all(r.y >= 0 for r in rows if r.y is not None)


@pytest.mark.xfail(strict=True, reason="K14: a dink under 4 ball widths and 4 ft/s is missed")
def test_a_soft_dink_that_stays_in_one_part_of_the_picture_is_found(tmp_path):
    """Seen along the court, a dink covers only about 3 ball widths, at under 3 ft/s."""
    dink = Shot(start=1.0, end=1.6, x=300.0, y=150.0, vx=-4.0, vy=-180.0, g=600.0, radius=4.0)

    def draw(image: np.ndarray, t: float) -> None:
        if at := dink.at(t):
            dot(image, *at, dink.radius, BALL_COLOUR)

    rows = ball_rows(tmp_path, draw)
    flying, real = in_flight(rows, dink), detected(rows)
    assert (real & flying).sum() >= 0.8 * flying.sum()
