"""The trained tracker through the ball stage: a tiny model learns a drawn clip on a CPU, and
the stage writes ball.parquet with it.

Each pytest worker that needs `model` trains its own, so tests about rows use `untrained`."""

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pytest

from dinkdata.ball.background import run_background
from dinkdata.ball.heatmap import run_trained_ball
from dinkdata.ball.network import HeatMapNet, save_network
from dinkdata.ball.paths import ball_rows
from dinkdata.ball.train import train
from dinkdata.ball.view import ball_view
from dinkdata.contracts.ball import BALL, MAX_PEAKS, BallRow
from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.tables import column
from dinkdata.court.floor import court_to_image
from tests.ball.clips import HEIGHT, WIDTH, Shot, dot, frame_table, quiet, write_clip
from tests.ball.training import BALL_COLOUR, SHOTS, TINY, TRAIN_VIDEO, DrawnBucket, draw_shots
from tests.court.drawn import camera as drawn_camera

RADIUS_PX = 10 * 360 / 1080
"""The eval's 10 px radius at 1080p, in this clip's pixels."""

PERSON = (150, 40, 40)
Draw = Callable[[np.ndarray, float], None]


def nothing(image: np.ndarray, t: float) -> None:
    pass


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> Path:
    bucket = DrawnBucket(tmp_path_factory.mktemp("bucket"))
    bucket.video(TRAIN_VIDEO, "train")
    bucket.labels(TRAIN_VIDEO, "train")
    return train(bucket.folder, bucket.videos, "tiny", TINY, device="cpu", log=quiet)


@pytest.fixture(scope="module")
def untrained(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("untrained") / "model.pt"
    save_network(path, HeatMapNet(TINY.network), TINY.network)
    return path


def track(
    tmp_path: Path,
    model: Path,
    shots: tuple[Shot, ...],
    *,
    seconds: float = 2.0,
    cut: tuple[int, ...] = (),
    camera: CameraCalibration | None = None,
    behind: Draw = nothing,
    front: Draw = nothing,
) -> pa.Table:
    """The stage's rows for a clip of `shots`, with more drawn behind and in front of the ball."""

    def draw(image: np.ndarray, t: float) -> None:
        behind(image, t)
        draw_shots(shots)(image, t)
        front(image, t)

    video = write_clip(tmp_path / "clip.mp4", seconds, draw, cut)
    frames = frame_table(video)
    run_background(video, frames, tmp_path / "backgrounds", log=quiet)
    out = tmp_path / "ball.parquet"
    run_trained_ball(
        video, frames, camera, tmp_path / "backgrounds", out, model, device="cpu", log=quiet
    )
    return BALL.read(out)


def test_a_tiny_model_learns_a_drawn_clip_and_the_stage_writes_its_ball(tmp_path, model):
    rows = track(tmp_path, model, SHOTS)
    assert column(rows, "frame").tolist() == list(range(60))
    right, wrong = 0, []
    for row in BALL.rows(rows):
        at = next((p for s in SHOTS if (p := s.at(row.t))), None)
        if row.interpolated:  # the gap between the shots is short enough to fill
            continue
        assert at or not row.visible, f"a ball in frame {row.frame}, which has none: {row.peaks}"
        if row.visible:
            assert row.x is not None and row.y is not None
            assert (row.x, row.y) in [(x, y) for x, y, _ in row.peaks]
            scores = [score for _, _, score in row.peaks]
            assert scores == sorted(scores, reverse=True)
            if at and np.hypot(row.x - at[0], row.y - at[1]) <= RADIUS_PX:
                right += 1
                continue
        if at:
            wrong.append((row.frame, at, row.peaks))
    assert right >= 48 and len(wrong) <= 6, f"{right} right, (frame, ball, peaks) wrong: {wrong}"


def test_every_frame_gets_one_row_with_its_own_time_across_a_dropped_frame(tmp_path, untrained):
    """58 frames don't fill the last window of 3."""
    rows = track(tmp_path, untrained, (), cut=(7, 30))
    assert column(rows, "frame").tolist() == list(range(58))
    assert column(rows, "t")[7] > column(rows, "t")[6] + 0.06
    assert column(rows, "t")[57] == pytest.approx(59 / 30, abs=1e-3)


def test_a_video_shorter_than_a_window_still_gets_its_rows(tmp_path, untrained):
    rows = track(tmp_path, untrained, (), seconds=2 / 30)
    assert column(rows, "frame").tolist() == [0, 1]


CAMERA = drawn_camera("dtl_high", 1 / 3)
"""A synthetic camera for this clip's 640x360."""


def test_a_ball_on_an_overlay_is_never_reported(tmp_path, model):
    left = [(0.0, 0.0), (320.0, 0.0), (320.0, 360.0), (0.0, 360.0)]
    covered = CAMERA.model_copy(update={"overlay_masks": [left]})
    rows = track(tmp_path, model, SHOTS, camera=covered)
    places = [p for r in BALL.rows(rows) for p in r.peaks]
    assert places and all(x >= 318 for x, _, _ in places)


def test_a_calibration_for_another_video_size_is_refused(tmp_path, untrained):
    with pytest.raises(ValueError, match="calibrated at 960x540"):
        track(tmp_path, untrained, (), seconds=0.5, camera=drawn_camera("dtl_high"))


def test_one_ball_with_two_equal_top_pixels_is_one_peak():
    """A GPU's short floats often give neighbouring pixels the same score."""
    import torch

    from dinkdata.ball.heatmap import find_peaks

    heat = torch.zeros(1, 40, 60)
    heat[0, 10, 20:22] = 0.9
    heat[0, 30, 50] = 0.4
    xy, scores = find_peaks(heat)
    assert scores[0].tolist() == pytest.approx([0.9, 0.4, 0.0])
    assert xy[0, 0].tolist() == pytest.approx([21.0, 10.5])
    assert xy[0, 1].tolist() == pytest.approx([50.5, 30.5])


RALLY = Shot(start=0.2, end=1.6, x=80.0, y=250.0, vx=330.0, vy=-280.0, radius=10.0)


CLOSE = CAMERA.model_copy(
    update={
        "intrinsics": CAMERA.intrinsics.model_copy(
            update={"fx": 5 * CAMERA.intrinsics.fx, "fy": 5 * CAMERA.intrinsics.fy}
        )
    }
)
"""CAMERA zoomed in on our net, so that a ball is as wide as the drawn one, about 20 px."""
ON_THE_BALL = 10.0
"""A peak on the drawn ball, in pixels. The tiny model saw no people, and beside one it places a
ball up to one of its input pixels off, which is 5 px here."""

KEPT = 0.7
"""The least share of a drawn flight that says our ball was followed and not lost. The rest depends
on what the tiny model learned, and on how slowly the ball moves far from the camera."""


def near(rows: pa.Table, *shots: Shot) -> np.ndarray:
    """Whether each frame of the shots has a ball on the drawn one."""
    found = zip(*(column(rows, c) for c in ("t", "x", "y", "visible")), strict=True)
    truth = [(next((p for s in shots if (p := s.at(t))), None), x, y, v) for t, x, y, v in found]
    return np.array(
        [v and np.hypot(x - p[0], y - p[1]) <= ON_THE_BALL for p, x, y, v in truth if p]
    )


def test_a_ball_that_passes_in_front_of_a_person_is_kept(tmp_path, model):
    """The rule-based tracker this one replaced lost a ball that touched a player (K14)."""

    def person(image: np.ndarray, t: float) -> None:
        left = round(230 + 30 * t)
        cv2.rectangle(image, (left, 60), (left + 110, 340), PERSON, -1)

    rows = track(tmp_path, model, (RALLY,), behind=person, camera=CLOSE)
    over = np.array(
        [230 + 30 * t < p[0] < 340 + 30 * t for t in column(rows, "t") if (p := RALLY.at(t))]
    )
    assert over.sum() >= 8
    assert near(rows, RALLY)[over].mean() >= 0.9


def test_a_ball_hidden_for_a_moment_is_still_followed(tmp_path, model):
    """How many hidden frames are filled depends on the tiny model, which can see a faint ball on
    the pillar. The exact rows of a gap are tested with given peaks below."""

    def pillar(image: np.ndarray, t: float) -> None:
        cv2.rectangle(image, (270, 0), (335, 360), PERSON, -1)

    rows = track(tmp_path, model, (RALLY,), front=pillar, camera=CLOSE)
    hidden = np.array([bool(p := RALLY.at(t)) and 281 < p[0] < 324 for t in column(rows, "t")])
    assert 3 <= hidden.sum() <= 10
    assert column(rows, "interpolated")[hidden].any()
    assert near(rows, RALLY).mean() >= KEPT


def test_a_flight_goes_on_across_dropped_frames_at_its_own_speed(tmp_path, model):
    """The clock runs on through the 3 missing frames, so the ball isn't faster there."""
    rows = track(tmp_path, model, (RALLY,), cut=(20, 21, 22), camera=CLOSE)
    assert column(rows, "frame").tolist() == list(range(57))
    assert near(rows, RALLY).mean() >= 0.9
    assert not column(rows, "interpolated").any()


def test_a_ball_that_leaves_the_picture_is_not_seen_outside_it(tmp_path, model):
    """Whether the gap is filled depends on what the tiny model sees at the edge, so that is
    tested with given peaks below."""
    lob = Shot(start=0.2, end=1.47, x=80.0, y=200.0, vx=300.0, vy=-700.0, g=1100.0, radius=10.0)
    rows = track(tmp_path, model, (lob,), camera=CLOSE)
    outside = np.array([bool(p := lob.at(t)) and p[1] < -lob.radius for t in column(rows, "t")])
    assert 3 <= outside.sum() <= 10
    assert not (column(rows, "visible") & ~column(rows, "interpolated"))[outside].any()
    inside = np.array([p[1] > 2 * lob.radius for t in column(rows, "t") if (p := lob.at(t))])
    assert near(rows, lob)[inside].mean() >= KEPT


def flight(
    start: tuple[float, ...], end: tuple[float, ...], t0: float, t1: float, rise: float
) -> Callable[[float], tuple[float, float] | None]:
    """A path in court feet (x, y, height) that rises `rise` feet on the way, in image pixels."""

    def at(t: float) -> tuple[float, float] | None:
        if not t0 <= t < t1:
            return None
        s = (t - t0) / (t1 - t0)
        x, y, h = (a + (b - a) * s for a, b in zip(start, end, strict=True))
        point = np.array([[x, y, h + 4 * rise * s * (1 - s)]])
        px, py = court_to_image(CAMERA, point, video_size=(WIDTH, HEIGHT))[0]
        return float(px), float(py)

    return at


def test_a_neighbours_ball_is_dropped_and_ours_is_kept(tmp_path, model):
    """The neighbour's ball flies beside ours and never crosses our net."""
    ours = flight((14, 40, 3), (6, 6, 3), 0.3, 1.5, rise=5)
    beside = flight((26, 43, 3), (26, 30, 3), 1.6, 2.6, rise=2)

    def balls(image: np.ndarray, t: float) -> None:
        for path in (ours, beside):
            if at := path(t):
                dot(image, *at, 10.0, BALL_COLOUR)

    for camera, kept in ((None, True), (CAMERA, False)):
        (folder := tmp_path / str(kept)).mkdir()
        rows = track(folder, model, (), seconds=3.0, camera=camera, front=balls)
        t, seen = column(rows, "t"), column(rows, "visible")
        assert seen[(t >= 0.3) & (t < 1.5)].mean() >= KEPT
        assert seen[t >= 1.65].any() == kept


def test_a_neighbours_ball_in_the_air_at_the_same_time_does_not_hide_ours(tmp_path, model):
    """Their rally is longer, so on its own it looks like the better path."""
    ours = flight((14, 40, 3), (6, 6, 3), 0.8, 1.9, rise=5)
    theirs = (
        flight((26, 43, 3), (26, 30, 3), 0.1, 1.0, rise=2),
        flight((26, 30, 3), (28, 42, 3), 1.0, 2.0, rise=2),
        flight((28, 42, 3), (26, 30, 3), 2.0, 2.9, rise=2),
    )

    def balls(image: np.ndarray, t: float) -> None:
        for path in (ours, *theirs):
            if at := path(t):
                dot(image, *at, 10.0, BALL_COLOUR)

    rows = track(tmp_path, model, (), seconds=3.0, camera=CAMERA, front=balls)
    found = [
        r.x is not None and r.y is not None and np.hypot(r.x - p[0], r.y - p[1]) <= ON_THE_BALL
        for r in BALL.rows(rows)
        if (p := ours(r.t))
    ]
    assert np.mean(found) >= KEPT


def linked(
    xy: np.ndarray, seen: np.ndarray, times: np.ndarray | None = None, *, score: float = 0.8
) -> list[BallRow]:
    """The rows of one clean peak a frame at `xy`, where `seen`, in a 1080p video. It has 30 fps
    unless `times` are given."""
    places, scores = np.zeros((len(xy), MAX_PEAKS, 2)), np.zeros((len(xy), MAX_PEAKS))
    places[:, 0], scores[:, 0] = xy, np.where(seen, score, 0.0)
    view = ball_view(None, (1920, 1080))
    times = np.arange(len(xy)) / 30 if times is None else times
    return ball_rows(places, scores, times, view, pixel=1.875, least_peak=0.01)[0]


def test_a_short_gap_is_filled_with_the_curve_and_marked_interpolated():
    k = np.arange(30)
    xy = np.column_stack([400 + 15 * k, 700 - 20 * k + 0.5 * k**2]).astype(float)
    hidden = (k >= 12) & (k <= 16)
    rows = linked(xy, ~hidden)
    assert [r.interpolated for r in rows] == hidden.tolist()
    for row, at in zip(rows, xy, strict=True):
        assert row.x is not None and row.y is not None
        assert np.hypot(row.x - at[0], row.y - at[1]) <= 1
    filled = [r.conf for r in rows if r.interpolated]
    assert max(filled) < min(r.conf for r in rows if not r.interpolated)


@pytest.mark.parametrize(("score", "conf"), [(0.3, 0.55), (0.5, 0.97), (1.0, 0.98)])
def test_a_linked_peak_is_as_sure_as_dev_rows_with_its_score_were_right(score, conf):
    k = np.arange(30)
    xy = np.column_stack([400 + 15 * k, 700 - 20 * k + 0.5 * k**2]).astype(float)
    rows = linked(xy, np.full(30, True), score=score)
    assert all(r.visible for r in rows)
    assert [r.conf for r in rows] == pytest.approx([conf] * 30)


def test_a_bounce_inside_a_gap_keeps_its_corner():
    """Too exact for the tiny model, so the peaks are given."""
    k = np.arange(30)
    xy = np.column_stack([400 + 15 * k, 500 + 20 * np.minimum(k, 28 - k)]).astype(float)
    hidden = (k >= 12) & (k <= 14)
    rows = linked(xy, ~hidden)
    for i in np.flatnonzero(hidden):
        assert rows[i].interpolated and rows[i].x is not None and rows[i].y is not None
        assert np.hypot(rows[i].x - xy[i, 0], rows[i].y - xy[i, 1]) <= 10


def test_a_ball_that_flies_along_the_pictures_edge_is_still_filled():
    k = np.arange(30)
    xy = np.column_stack([400 + 15 * k, np.full(30, 4)]).astype(float)
    assert linked(xy, k != 15)[15].interpolated


def test_a_gap_with_dropped_frames_is_filled_by_the_clock():
    """The ball is hidden for 6 camera frames and 3 of them are missing. Spread evenly over the
    3 rows that are left, the ball would be over 20 px off in one of them. The peaks are given,
    because the tiny model sees false balls on whatever hides the drawn one."""
    k = np.delete(np.arange(33), [13, 14, 15])
    xy = np.column_stack([400 + 15 * k, 700 - 20 * k + 0.5 * k**2]).astype(float)
    hidden = (k >= 12) & (k <= 17)
    assert hidden.sum() == 3
    rows = linked(xy, ~hidden, k / 30)
    for i in np.flatnonzero(hidden):
        assert rows[i].interpolated and rows[i].x is not None and rows[i].y is not None
        assert np.hypot(rows[i].x - xy[i, 0], rows[i].y - xy[i, 1]) <= 10


def two_peaks(ball: np.ndarray, head: np.ndarray, score: float) -> list[BallRow]:
    """The rows of a ball that scores 0.8 where it isn't NaN, and a head at `score` where it
    isn't NaN, at 30 fps."""
    places, scores = np.zeros((len(ball), MAX_PEAKS, 2)), np.zeros((len(ball), MAX_PEAKS))
    flying = np.isfinite(ball[:, 0])
    places[:, 0], scores[:, 0] = np.nan_to_num(ball), np.where(flying, 0.8, 0.0)
    places[:, 1], scores[:, 1] = np.nan_to_num(head), np.where(np.isfinite(head[:, 0]), score, 0.0)
    best_first = np.argsort(-scores, axis=1)
    places = np.take_along_axis(places, best_first[..., None], axis=1)
    scores = np.take_along_axis(scores, best_first, axis=1)
    view = ball_view(None, (1920, 1080))
    return ball_rows(places, scores, np.arange(len(ball)) / 30, view, pixel=1.875, least_peak=0.01)[
        0
    ]


@pytest.mark.parametrize("score", [0.4, 0.8, 0.98])
@pytest.mark.parametrize(
    "jitter", [[(0, 0)], [(-4, -4), (0, 0), (6, 2)]], ids=["steady", "jumps between pixels"]
)
def test_a_peak_that_hardly_moves_is_never_the_ball(score, jitter):
    """A head can look exactly like the ball. It drifts, or its peak jumps by a few pixels of
    the network's input, and it stays in the picture for 4 s after our ball's last flight."""
    k = np.arange(180)
    ball = np.column_stack([400 + 15 * k, 700 - 20 * k + 0.35 * k**2]).astype(float)
    ball[(k < 5) | (k >= 60)] = np.nan
    head = np.array([1500.0, 300.0]) + np.column_stack([0.4 * k, 0.2 * k])
    head += np.array(jitter)[k % len(jitter)]
    rows = two_peaks(ball, head, score)
    flying = np.isfinite(ball[:, 0])
    assert [r.visible for r in rows] == flying.tolist()
    for i in np.flatnonzero(flying):
        assert [rows[i].x, rows[i].y] == pytest.approx(ball[i].tolist())


K14_HEADS = {
    "walks at 2.5 ft/s": (75, 180, [(0, 0)], 3.0),
    "jumps between pixels and stays 2 s": (75, 135, [(-4, -4), (0, 0), (6, 2)], 0.0),
    "is first seen as the ball arrives": (60, 180, [(0, 0)], 0.0),
}
"""The frames a head is there, how its peak jumps, and the pixels it moves in a frame. A ball is
about 9 px wide here, so 3 px a frame is 2.5 ft/s."""


@pytest.mark.xfail(strict=True, reason="K14: these heads are still taken for the ball")
@pytest.mark.parametrize(("start", "end", "jumps", "speed"), K14_HEADS.values(), ids=K14_HEADS)
def test_a_head_that_looks_like_a_moving_ball_is_never_the_ball(start, end, jumps, speed):
    k = np.arange(180)
    ball = np.column_stack([400 + 15 * k, 700 - 20 * k + 0.35 * k**2]).astype(float)
    head = ball[59] + (4, 4) + np.column_stack([speed * (k - 59), 0 * k])
    head += np.array(jumps)[k % len(jumps)]
    head[(k < start) | (k >= end)] = np.nan
    ball[(k < 5) | (k >= 60)] = np.nan
    assert max(i for i, r in enumerate(two_peaks(ball, head, 0.8)) if r.visible) <= 61


def test_a_smash_away_from_a_low_camera_is_found_though_its_path_bends_up():
    """Above the camera's height, a ball that flies away drops towards the horizon ever slower."""
    camera = drawn_camera("dtl_low", 1.0)
    t = np.arange(14) / 30
    points = np.column_stack([10 + 0 * t, 30 - 60 * t, 8 - 10 * t - 32.2 * t**2 / 2])
    xy = court_to_image(camera, points, video_size=(1920, 1080))
    assert all(r.visible for r in linked(xy, np.full(14, True)))


def test_one_soft_dink_along_the_cameras_line_is_found():
    """It lasts 0.6 s and rises 81 px. The ball isn't seen for 1 s before and after it."""
    s = np.arange(-30, 48) / 18
    flying = (s >= 0) & (s < 1)
    ball = np.column_stack([900 - 7 * s, 450 - 4 * 81 * s * (1 - s)])
    rows = linked(ball, flying)
    assert np.mean([r.visible for r, up in zip(rows, flying, strict=True) if up]) >= 0.8


@pytest.mark.xfail(strict=True, reason="K14: a place the ball keeps coming back to looks still")
def test_soft_dinks_along_the_cameras_line_are_found():
    """Each goes up and down by 40 px in the same place, as seen from behind the baseline."""
    s = np.arange(300) % 30 / 30
    ball = np.column_stack([np.full(300, 960.0), 500 - 4 * 40 * s * (1 - s)])
    assert np.mean([r.visible for r in linked(ball, np.full(300, True))]) >= 0.8


def dead_ball(rest: int) -> np.ndarray:
    """A ball that flies for 45 frames, drops at the net and lies there for `rest` more."""
    k = np.arange(45)
    fly = np.column_stack([400 + 15 * k, 700 - 20 * k + 0.35 * k**2])
    fall = np.column_stack([np.full(12, 1062), 500 + 1.2 * np.arange(12) ** 2])
    fly[:, 1] += 500 - fly[-1, 1]
    return np.concatenate([fly, fall, np.tile(fall[-1] + (1, 1), (rest, 1))])


def test_a_ball_is_followed_until_it_lies_still():
    ball = dead_ball(rest=40)
    rows = linked(ball, np.full(len(ball), True))
    assert [r.visible for r in rows] == [True] * len(ball)
    for row, at in zip(rows, ball, strict=True):
        assert np.hypot((row.x or 0) - at[0], (row.y or 0) - at[1]) <= 10


def test_a_ball_that_lies_still_is_followed_for_2_s_at_most():
    ball = dead_ball(rest=300)
    rows = linked(ball, np.full(len(ball), True))
    last = max(k for k, r in enumerate(rows) if r.visible)
    assert 100 <= last <= 57 + 60


def test_what_the_ball_leaves_behind_for_a_moment_is_not_the_ball():
    """The peak that stays on a paddle for 0.3 s after a hit wasn't there before the ball."""
    k = np.arange(60)
    ball = np.column_stack([400 + 15 * k, 700 - 20 * k + 0.35 * k**2]).astype(float)
    ball[40:] = ball[39] + (3, 3)
    rows = linked(ball, k < 49)
    assert max(i for i, r in enumerate(rows) if r.visible) <= 42


@pytest.mark.parametrize("score", [0.4, 0.8, 0.98])
@pytest.mark.parametrize("speed", [0, 0.2, 0.5, 1])
def test_a_head_where_a_flight_ends_is_never_the_ball(score, speed):
    """The ball is lost at a hit, right in front of a head that was there before it came.
    The head moves by `speed` pixels a frame."""
    k = np.arange(180)
    ball = np.column_stack([400 + 15 * k, 700 - 20 * k + 0.35 * k**2]).astype(float)
    head = ball[59] + (4, 4) + np.column_stack([speed * (k - 59), 0 * k])
    ball[(k < 5) | (k >= 60)] = np.nan
    rows = two_peaks(ball, head, score)
    seen = [i for i, r in enumerate(rows) if r.visible]
    assert min(seen) <= 6 and max(seen) <= 61


@pytest.mark.parametrize("hidden", [0, 8, 20])
def test_a_head_the_ball_hides_as_it_comes_is_never_the_ball(hidden):
    k = np.arange(180)
    ball = np.column_stack([400 + 15 * k, 700 - 20 * k + 0.35 * k**2]).astype(float)
    head = np.tile(ball[59] + (4, 4), (180, 1))
    head[60 - hidden : 60] = np.nan
    ball[(k < 5) | (k >= 60)] = np.nan
    seen = [i for i, r in enumerate(two_peaks(ball, head, 0.8)) if r.visible]
    assert min(seen) <= 6 and max(seen) <= 61


@pytest.mark.parametrize("drift", [0, 0.3, 1])
def test_a_dead_ball_that_rolls_to_a_head_and_vanishes_is_not_followed_onto_it(drift):
    """The head moves by `drift` pixels a frame. Beside a moving head the whole piece can go."""
    ball = dead_ball(rest=140).astype(float)
    k = np.arange(len(ball))
    ball[57:, 0] += k[57:] - 57
    head = ball[90] + (45, 0) + np.column_stack([drift * (k - 90), 0 * k])
    ball[90:] = np.nan
    last = max(i for i, r in enumerate(two_peaks(ball, head, 0.8)) if r.visible)
    assert (85 if drift == 0 else 50) <= last <= 90


def test_following_stops_where_the_next_flight_begins():
    ball = dead_ball(rest=30).astype(float)
    k = np.arange(1, 41)
    serve = ball[-1] + np.column_stack([-15 * k, -14 * k + 0.35 * k**2])
    ball = np.concatenate([ball, serve])
    for row, at in zip(linked(ball, np.full(len(ball), True)), ball, strict=True):
        assert row.x is not None and row.y is not None
        assert np.hypot(row.x - at[0], row.y - at[1]) <= 10


def test_what_stays_where_the_next_flight_begins_is_not_the_ball():
    """A hand stays where the ball lay, once the ball is served from there."""
    ball = dead_ball(rest=20).astype(float)
    k = np.arange(1, 41)
    serve = ball[-1] + np.column_stack([-15 * k, -14 * k + 0.35 * k**2])
    ball = np.concatenate([ball, serve])
    hand = np.tile(ball[-41], (len(ball), 1))
    hand[:-40] = np.nan
    for row, at in zip(two_peaks(ball, hand, 0.8)[-35:], ball[-35:], strict=True):
        assert row.x is not None and row.y is not None
        assert np.hypot(row.x - at[0], row.y - at[1]) <= 10


def test_following_is_timed_by_the_timestamps():
    """At half the frame rate, 2 s is half as many frames."""
    ball = dead_ball(rest=300)
    times = np.arange(len(ball)) / 30
    times[57:] = times[57] + np.arange(300) / 15
    rows = linked(ball, np.full(len(ball), True), times)
    assert 75 <= max(k for k, r in enumerate(rows) if r.visible) <= 57 + 30


def test_our_ball_is_kept_where_it_flies_across_a_head():
    k = np.arange(60)
    ball = np.column_stack([400 + 15 * k, 700 - 20 * k + 0.35 * k**2]).astype(float)
    rows = two_peaks(ball, np.tile(ball[30], (60, 1)), 0.9)
    for row, at in zip(rows, ball, strict=True):
        assert row.x is not None and row.y is not None
        assert np.hypot(row.x - at[0], row.y - at[1]) <= 10


def test_our_ball_is_seen_beside_a_head_it_flies_past():
    """The head's own peak goes. The ball's stays, even in the frames it is as close as 15 px."""
    k = np.arange(60)
    ball = np.column_stack([400 + 15 * k, 700 - 20 * k + 0.35 * k**2]).astype(float)
    rows = two_peaks(ball, np.tile(ball[30] + (0, 15), (60, 1)), 0.9)
    assert [(r.x, r.y) for r in rows] == [tuple(at) for at in ball.tolist()]


def test_the_gap_of_a_ball_that_leaves_the_picture_stays_empty():
    """Near the top edge the peaks slow down, because they are on the part of the ball that still
    shows. So a curve through them stays inside the picture, where the ball isn't."""
    up = [230, 194, 160, 128, 99, 73, 50, 32, 19, 11, 7, 5]
    y = np.array([*up, *[np.nan] * 5, *up[::-1]])
    xy = np.column_stack([400 + 15 * np.arange(len(y)), y])
    outside = np.isnan(y)
    assert [r.visible for r in linked(np.nan_to_num(xy), ~outside)] == (~outside).tolist()
