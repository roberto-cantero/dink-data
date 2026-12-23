"""The trained tracker through the ball stage: a tiny model learns a drawn clip on a CPU, and
the stage writes ball.parquet with it.

Each pytest worker that needs `model` trains its own, so tests about rows use `untrained`."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from dinkdata.ball.background import run_background
from dinkdata.ball.heatmap import run_trained_ball
from dinkdata.ball.network import HeatMapNet, save_network
from dinkdata.ball.train import train
from dinkdata.contracts.ball import BALL
from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.tables import column
from tests.ball.clips import Shot, frame_table, quiet, write_clip
from tests.ball.training import SHOTS, TINY, TRAIN_VIDEO, DrawnBucket, draw_shots
from tests.court.drawn import camera as drawn_camera

RADIUS_PX = 10 * 360 / 1080
"""The eval's 10 px radius at 1080p, in this clip's pixels."""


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
) -> pa.Table:
    video = write_clip(tmp_path / "clip.mp4", seconds, draw_shots(shots), cut)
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
        assert at or not row.visible, f"a ball in frame {row.frame}, which has none: {row.peaks}"
        if row.visible:
            assert row.x is not None and row.y is not None
            assert (row.x, row.y, row.conf) == row.peaks[0]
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
