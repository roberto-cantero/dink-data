"""Training on the rules tracker's sure rows, and starting from an earlier version."""

import json

import cv2
import numpy as np
import pytest
import torch

from dinkdata.ball.clips import Clip, ClipError
from dinkdata.ball.network import NetworkConfig
from dinkdata.ball.sure import CLIP_FRAMES, agreed, sure_clips, sure_files
from dinkdata.ball.train import TrainError
from dinkdata.contracts.ball import BALL, BallRow
from dinkdata.contracts.frames import FRAMES
from dinkdata.contracts.tables import column
from tests.ball.clips import floor, quiet
from tests.ball.test_train import QUICK, run
from tests.ball.training import DEV_VIDEO, SHOTS, TRAIN_VIDEO, DrawnBucket

RUN = "rules-run"
SURE, UNSURE = 0.5, 0.49  # on both sides of the floor, whatever REAL_DETECTION_CONF is


def track(
    bucket: DrawnBucket,
    video_id: str,
    conf: dict[int, float] | None = None,
    *,
    filled: tuple[int, ...] = (),
    tracker: str = "rules",
    late_s: float = 0.0,
) -> None:
    """A run of `tracker` that finds every ball of SHOTS. `conf` holds the frames that aren't
    SURE, and `filled` the interpolated ones."""
    folder = bucket.folder / "runs" / RUN / video_id
    (folder / "backgrounds").mkdir(parents=True)
    cv2.imwrite(str(folder / "backgrounds" / "00000000_00002000.png"), floor()[:, :, ::-1])
    (folder / "ball_tracker.txt").write_text(f"{tracker}\n")
    times = column(FRAMES.read(bucket.videos / f"{video_id}.frames.parquet"), "t")
    rows = []
    for frame, t in enumerate(times):
        at = next((p for s in SHOTS if (p := s.at(t))), None)
        x, y = at or (None, None)
        rows.append(
            BallRow(
                frame=frame, t=float(t) + late_s, x=x, y=y, visible=at is not None,
                conf=(conf or {}).get(frame, SURE), interpolated=frame in filled, peaks=[],
            )
        )  # fmt: skip
    BALL.write(BALL.table(rows), folder / "ball.parquet")


@pytest.fixture
def bucket(tmp_path) -> DrawnBucket:
    made = DrawnBucket(tmp_path)
    made.video(TRAIN_VIDEO, "train")
    return made


def clips(bucket: DrawnBucket, per_video: int = 10, seed: int = 0) -> list[Clip]:
    files = sure_files(bucket.folder, RUN)
    return sure_clips(
        bucket.folder, bucket.videos, files,
        per_video=per_video, seed=seed, height=72, width=128, log=quiet,
    )  # fmt: skip


def test_only_sure_rows_are_judged(bucket):
    track(bucket, TRAIN_VIDEO, {3: UNSURE}, filled=(5,))
    first, second, third = clips(bucket)
    assert len(first) == CLIP_FRAMES == 16
    assert np.flatnonzero(~first.judged).tolist() == [3, 5]
    # Frames 27 to 32 are between the shots. The tracker saw no ball there, which isn't proof.
    assert np.flatnonzero(~second.judged).tolist() == [11, 12, 13, 14, 15]
    assert np.flatnonzero(~third.judged).tolist() == [0]


def test_a_clips_ball_is_where_the_picture_shows_it(bucket):
    track(bucket, TRAIN_VIDEO)
    clip = clips(bucket)[0]
    checked = 0
    for picture, (x, y), judged in zip(clip.pictures, clip.xy, clip.judged, strict=True):
        if judged:
            off = np.abs(picture.astype(int) - clip.background).sum(axis=2)
            down, across = np.unravel_index(off.argmax(), off.shape)
            assert abs(across + 0.5 - x) <= 2 and abs(down + 0.5 - y) <= 2
            checked += 1
    assert checked >= 10


def test_a_stretch_with_too_few_sure_rows_gives_no_clip(bucket):
    track(bucket, TRAIN_VIDEO, dict.fromkeys(range(9), UNSURE))  # 7 of the first 16 are sure
    assert len(clips(bucket)) == 2


def test_the_seed_picks_the_clips(bucket):
    track(bucket, TRAIN_VIDEO)

    def picked(seed: int) -> bytes:
        (clip,) = clips(bucket, per_video=1, seed=seed)
        return clip.pictures.tobytes()

    assert picked(0) == picked(0)
    assert len({picked(seed) for seed in range(8)}) > 1


def test_a_game_from_another_split_is_refused(bucket):
    bucket.video(DEV_VIDEO, "dev")
    track(bucket, TRAIN_VIDEO)
    track(bucket, DEV_VIDEO)
    with pytest.raises(ClipError, match=f"{DEV_VIDEO} is in the dev split"):
        sure_files(bucket.folder, RUN)


def test_a_folder_without_a_catalog_is_refused(bucket):
    track(bucket, TRAIN_VIDEO)
    (bucket.folder / "catalog" / "catalog.parquet").unlink()
    with pytest.raises(ClipError, match=r"catalog\.parquet is missing"):
        sure_files(bucket.folder, RUN)


def test_a_run_of_a_trained_tracker_is_refused(bucket):
    track(bucket, TRAIN_VIDEO, tracker="v3")
    with pytest.raises(ClipError, match="wasn't tracked by the rules tracker"):
        sure_files(bucket.folder, RUN)


def test_a_run_that_isnt_there_is_refused(bucket):
    with pytest.raises(ClipError, match="has no ball.parquet"):
        sure_files(bucket.folder, "typo")


def test_rows_from_another_copy_of_the_video_are_refused(bucket):
    track(bucket, TRAIN_VIDEO, late_s=1 / 30)
    with pytest.raises(ClipError, match="doesn't match the times"):
        clips(bucket)


class OnePlace(torch.nn.Module):
    """A network that finds a ball at one place of the crop in every frame."""

    def __init__(self, across: int, down: int) -> None:
        super().__init__()
        self.place = across, down

    def forward(self, pictures: torch.Tensor) -> torch.Tensor:
        across, down = self.place
        logits = torch.full((1, 3, 72, 128), -20.0)
        logits[..., down, across] = 5.0
        return logits


def still_clip(places: list[tuple[float, float]]) -> Clip:
    size = len(places)
    return Clip(
        video_id=TRAIN_VIDEO, pictures=np.zeros((size, 72, 128, 3), np.uint8),
        background=np.zeros((72, 128, 3), np.uint8), xy=np.array(places),
        judged=np.ones(size, bool), masked=np.zeros(size, bool), mask=np.ones((72, 128), bool),
        radius=np.array([2.0, 2.0]),
    )  # fmt: skip


def test_a_row_counts_only_where_the_trained_version_has_its_best_peak():
    at, away = (40.5, 30.5), (50.0, 30.0)
    mostly, rarely = still_clip([at, at, away, at, at]), still_clip([at, away, away, away, at])
    (kept,) = agreed([mostly, rarely], OnePlace(40, 30), 3, device="cpu", log=quiet)
    assert kept.judged.tolist() == [True, True, False, True, True]
    with pytest.raises(ClipError, match="agrees with too few"):
        agreed([rarely], OnePlace(40, 30), 3, device="cpu", log=quiet)


def test_the_check_needs_sure_rows(bucket):
    with pytest.raises(TrainError, match="needs --sure-rows"):
        run(bucket, "a", QUICK.model_copy(update={"sure_check": "v3"}))


def test_the_check_runs_the_version_it_names(bucket):
    """4 steps teach it nothing, so it agrees with none of the balls."""
    track(bucket, TRAIN_VIDEO)
    bucket.labels(TRAIN_VIDEO, "train")
    run(bucket, "first")
    with pytest.raises(ClipError, match="agrees with too few"):
        run(bucket, "a", QUICK.model_copy(update={"sure_run": RUN, "sure_check": "first"}))


def test_training_on_sure_rows_records_the_run_and_its_files(bucket):
    track(bucket, TRAIN_VIDEO)
    model = run(bucket, "sure", QUICK.model_copy(update={"sure_run": RUN}))
    record = json.loads((model.parent / "training.json").read_text())
    assert record["config"]["sure_run"] == RUN
    assert record["labels"] == [f"runs/{RUN}/{TRAIN_VIDEO}/ball.parquet"]


@pytest.mark.parametrize("other", [{"half": True}, {"holdout": 1}])
def test_sure_rows_cant_be_combined_with_what_picks_clicked_clips(bucket, other):
    with pytest.raises(TrainError, match="can't be combined"):
        run(bucket, "both", QUICK.model_copy(update={"sure_run": RUN} | other))


def test_training_starts_from_the_weights_of_another_version(bucket):
    bucket.labels(TRAIN_VIDEO, "train")
    first = run(bucket, "first")
    still = QUICK.model_copy(update={"start": "first", "learning_rate": 1e-12, "seed": 1})
    second = run(bucket, "second", still)
    a, b = (torch.load(m, weights_only=True)["weights"] for m in (first, second))
    learned = [name for name in a if name.endswith("weight")]
    assert all(torch.allclose(a[name], b[name], atol=1e-6) for name in learned)


def test_starting_from_a_version_cant_be_combined_with_held_out_videos(bucket):
    with pytest.raises(TrainError, match="may have trained on the videos"):
        run(bucket, "a", QUICK.model_copy(update={"start": "first", "holdout": 1}))


def test_starting_from_a_version_that_doesnt_fit_is_refused(bucket):
    bucket.labels(TRAIN_VIDEO, "train")
    with pytest.raises(TrainError, match="nothing/model.pt is missing"):
        run(bucket, "a", QUICK.model_copy(update={"start": "nothing"}))
    run(bucket, "first")
    wider = NetworkConfig(frames=3, height=24, width=40, channels=8)
    with pytest.raises(TrainError, match="another network"):
        run(bucket, "b", QUICK.model_copy(update={"start": "first", "network": wider}))


def test_dink_ball_train_takes_both_options(bucket):
    from typer.testing import CliRunner

    from dinkdata.cli import app

    track(bucket, TRAIN_VIDEO)
    bucket.labels(TRAIN_VIDEO, "train")
    args = ["ball", "train", "--folder", str(bucket.folder), "--videos", str(bucket.videos)]
    args += ["--frames", "3", "--height", "24", "--width", "40", "--channels", "4"]
    args += ["--steps", "2", "--batch", "1", "--device", "cpu"]
    for version, extra in (("v7", ["--sure-rows", RUN]), ("v8", ["--start-from", "v7"])):
        done = CliRunner().invoke(app, [*args, "--version", version, *extra])
        assert done.exit_code == 0, done.output
    checked = ["--version", "v9", "--sure-rows", RUN, "--sure-check", "v404"]
    refused = CliRunner().invoke(app, [*args, *checked])
    assert refused.exit_code == 1
    assert "v404/model.pt is missing" in refused.output
    record = json.loads((bucket.folder / "models/ball/v8/training.json").read_text())
    assert record["config"]["start"] == "v7"
    assert record["labels"] == [f"labels/ball/{TRAIN_VIDEO}/robby/v1.parquet"]
