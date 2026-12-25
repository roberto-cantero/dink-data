"""A drawn bucket for the trained tracker's tests: one or more labelled clips. No real footage."""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from dinkdata.ball.network import NetworkConfig
from dinkdata.ball.train import TrainConfig
from dinkdata.contracts.ball import BALL_LABELS, BallLabelRow
from dinkdata.contracts.catalog import CATALOG, CatalogRow
from dinkdata.contracts.common import Split
from dinkdata.contracts.frames import FRAMES
from dinkdata.contracts.tables import column
from tests.ball.clips import Shot, dot, frame_table, write_clip

TRAIN_VIDEO = "v_5eed00000000b001"
DEV_VIDEO = "v_5eed00000000b002"
BALL_COLOUR = (215, 240, 40)
SHOTS = (
    Shot(start=0.0, end=0.9, x=60.0, y=250.0, vx=500.0, vy=-300.0, radius=10.0),
    Shot(start=1.1, end=2.0, x=590.0, y=120.0, vx=-520.0, vy=-40.0, radius=10.0),
)
"""Two shots with 0.2 s and no ball between them."""

TINY = TrainConfig(
    network=NetworkConfig(frames=3, height=72, width=128, channels=16),
    steps=120,
    batch=2,
    learning_rate=5e-3,
)
"""Learns SHOTS from every one of seeds 0 to 39, with 54 of 54 balls right. With 8 channels some
starting weights never learn which picture of the window is which, and a rounding difference
between machines is enough to land there. 80 steps are too few for 2 of the 40 seeds."""


def draw_shots(shots: Sequence[Shot]) -> Callable[[np.ndarray, float], None]:
    def draw(image: np.ndarray, t: float) -> None:
        for shot in shots:
            if at := shot.at(t):
                dot(image, *at, shot.radius, BALL_COLOUR)

    return draw


class DrawnBucket:
    """`folder` is laid out like the R2 bucket, and `videos` like data/videos."""

    def __init__(self, root: Path) -> None:
        self.folder, self.videos = root / "r2", root / "videos"
        self.videos.mkdir(parents=True)
        self.rows: list[CatalogRow] = []

    def video(self, video_id: str, split: Split, shots: Sequence[Shot] = SHOTS) -> None:
        video = write_clip(self.videos / f"{video_id}.mp4", 2.0, draw_shots(shots))
        FRAMES.write(frame_table(video), self.videos / f"{video_id}.frames.parquet")
        self.rows.append(
            CatalogRow(
                video_id=video_id, facility_id=f"f_{video_id[2:]}", camera_id=f"c_{video_id[2:]}",
                uploaded_at=None, duration_s=2.0, fps_nominal=30.0, size_bytes=1000,
                setup="dtl_low",
                split=split, fetched=True, notes=None,
            )
        )  # fmt: skip
        path = self.folder / "catalog" / "catalog.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        CATALOG.write(CATALOG.table(self.rows), path)

    def labels(
        self,
        video_id: str,
        split: Split,
        shots: Sequence[Shot] = SHOTS,
        *,
        late_s: float = 0.0,
    ) -> Path:
        """Label every frame. `late_s` shifts the labels' times away from the video's."""
        times = column(FRAMES.read(self.videos / f"{video_id}.frames.parquet"), "t")
        rows = []
        for frame, t in enumerate(times):
            at = next((p for s in shots if (p := s.at(t))), None)
            x, y = at or (None, None)
            rows.append(
                BallLabelRow(
                    frame=frame, t=float(t) + late_s, x=x, y=y, visible=at is not None,
                    clicked=at is not None, split=split,
                )
            )  # fmt: skip
        path = self.folder / "labels" / "ball" / video_id / "robby" / "v1.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        BALL_LABELS.write(BALL_LABELS.table(rows), path)
        return path
