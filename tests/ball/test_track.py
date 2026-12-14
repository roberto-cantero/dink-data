"""The ball stage on drawn clips: the ball is found, and people, shadows and other balls aren't."""

from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa

from dinkdata.ball import REAL_DETECTION_CONF
from dinkdata.ball.background import run_background
from dinkdata.ball.track import run_ball
from dinkdata.contracts.ball import BALL
from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.tables import column
from tests.ball.clips import Shot, dot, frame_table, quiet, write_clip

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
