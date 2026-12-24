"""`train` reads only train clips, goes on after a stop, and never replaces a finished model."""

import json
from pathlib import Path

import pytest
import torch

from dinkdata.ball.clips import ClipError
from dinkdata.ball.network import NetworkConfig
from dinkdata.ball.train import TrainConfig, TrainError, train
from tests.ball.clips import quiet
from tests.ball.training import DEV_VIDEO, TRAIN_VIDEO, DrawnBucket

QUICK = TrainConfig(
    network=NetworkConfig(frames=3, height=24, width=40, channels=4), steps=4, batch=2
)
"""Too small to learn anything."""


@pytest.fixture(scope="module")
def bucket(tmp_path_factory) -> DrawnBucket:
    """One train and one dev video, both labelled. The dev label file can't be read, so any
    training that opens it fails."""
    made = DrawnBucket(tmp_path_factory.mktemp("bucket"))
    made.video(TRAIN_VIDEO, "train")
    made.labels(TRAIN_VIDEO, "train")
    made.video(DEV_VIDEO, "dev")
    made.labels(DEV_VIDEO, "dev").write_text("not a label file")
    return made


def run(bucket: DrawnBucket, version: str, config: TrainConfig = QUICK, **kwargs) -> Path:
    args = {"device": "cpu", "log": quiet} | kwargs
    return train(bucket.folder, bucket.videos, version, config, **args)


def test_only_train_labels_are_read_and_the_record_lists_them(bucket):
    model = run(bucket, "a")
    record = json.loads((model.parent / "training.json").read_text())
    assert record["labels"] == [f"labels/ball/{TRAIN_VIDEO}/robby/v1.parquet"]
    assert record["config"] == QUICK.model_dump()
    assert record["seconds"] > 0


def test_a_video_from_another_split_is_refused(bucket):
    with pytest.raises(ClipError, match=f"{DEV_VIDEO} is in the dev split"):
        run(bucket, "b", only=[DEV_VIDEO])


def test_labels_whose_own_split_isnt_train_are_refused(tmp_path):
    made = DrawnBucket(tmp_path)
    made.video(TRAIN_VIDEO, "train")
    made.labels(TRAIN_VIDEO, "test")
    with pytest.raises(ClipError, match="labels of another split"):
        run(made, "a")


def test_labels_made_from_another_copy_of_the_video_are_refused(tmp_path):
    made = DrawnBucket(tmp_path)
    made.video(TRAIN_VIDEO, "train")
    made.labels(TRAIN_VIDEO, "train", late_s=1 / 30)
    with pytest.raises(ClipError, match="doesn't match the times"):
        run(made, "a")


def test_a_stopped_run_goes_on_and_ends_with_the_same_model(bucket):
    def stop_once(line: str) -> None:
        if line == "step 2: saved":
            raise KeyboardInterrupt

    whole = run(bucket, "whole", save_every_s=0)
    with pytest.raises(KeyboardInterrupt):
        run(bucket, "stopped", save_every_s=0, log=stop_once)
    lines: list[str] = []
    resumed = run(bucket, "stopped", save_every_s=0, log=lines.append)
    assert "going on from step 2 of 4" in lines
    record = json.loads((resumed.parent / "training.json").read_text())
    assert len(record["sessions"]) == 2
    a, b = (torch.load(m, weights_only=True)["weights"] for m in (whole, resumed))
    assert all(torch.equal(a[name], b[name]) for name in a)


def test_a_stopped_run_doesnt_go_on_with_other_settings(bucket):
    def stop(line: str) -> None:
        if line == "step 2: saved":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(bucket, "changed", save_every_s=0, log=stop)
    with pytest.raises(TrainError, match="other settings"):
        run(bucket, "changed", QUICK.model_copy(update={"seed": 1}))


def test_a_finished_version_is_never_replaced(bucket):
    model = run(bucket, "done")
    before = model.read_bytes()
    with pytest.raises(TrainError, match="never replaced"):
        run(bucket, "done")
    assert model.read_bytes() == before


def test_held_out_videos_are_scored_and_not_trained_on(tmp_path):
    made = DrawnBucket(tmp_path)
    for video_id in (TRAIN_VIDEO, DEV_VIDEO):
        made.video(video_id, "train")
        made.labels(video_id, "train")
    model = run(made, "a", QUICK.model_copy(update={"holdout": 1}))
    record = json.loads((model.parent / "training.json").read_text())
    assert len(record["held_out_videos"]) == 1
    assert [s["step"] for s in record["held_out_scores"]] == [4]
    with pytest.raises(TrainError, match="can't hold out 2 of 2"):
        run(made, "b", QUICK.model_copy(update={"holdout": 2}))


def test_a_half_cant_be_combined_with_held_out_videos(tmp_path):
    made = DrawnBucket(tmp_path)
    both = QUICK.model_copy(update={"half": True, "holdout": 1})
    with pytest.raises(TrainError, match="less than half"):
        run(made, "both", both)


def test_half_trains_on_half_of_the_clips_and_the_record_lists_them(tmp_path):
    made = DrawnBucket(tmp_path)
    for video_id in (TRAIN_VIDEO, DEV_VIDEO):
        made.video(video_id, "train")
        made.labels(video_id, "train")
    lines: list[str] = []
    model = run(made, "half", QUICK.model_copy(update={"half": True}), log=lines.append)
    record = json.loads((model.parent / "training.json").read_text())
    assert record["config"]["half"] is True
    assert len(record["labels"]) == 1
    assert any("1 clips of 1 train videos" in line for line in lines)


def test_dink_ball_train_writes_a_model_and_explains_a_refusal(bucket):
    from typer.testing import CliRunner

    from dinkdata.cli import app

    args = ["ball", "train", "--folder", str(bucket.folder), "--videos", str(bucket.videos)]
    small = ["--frames", "3", "--height", "24", "--width", "40", "--channels", "4"]
    small += ["--steps", "2", "--batch", "1", "--device", "cpu"]
    done = CliRunner().invoke(app, [*args, "--version", "v7", *small])
    assert done.exit_code == 0, done.output
    assert (bucket.folder / "models/ball/v7/model.pt").exists()
    assert "rclone copy" in done.output and "r2:dinkdata/models/ball/v7" in done.output
    half = CliRunner().invoke(app, [*args, "--version", "v9", *small, "--half"])
    assert half.exit_code == 1  # half of one clip is none
    assert "half of the clips" in half.output
    for extra, message in (
        (["--version", "v8", "--only", DEV_VIDEO], "in the dev split"),
        (["--version", "best"], "such as v1"),
        (["--version", "v8", "--height", "25"], "height"),
    ):
        refused = CliRunner().invoke(app, [*args, *small, *extra])
        assert refused.exit_code == 1
        assert message in refused.output
