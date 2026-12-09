"""`open_run` finds a run's local inputs, and the stage list runs Marti's stages end to end."""

import json
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from dinkdata.contracts.catalog import CATALOG, CatalogRow
from dinkdata.contracts.common import load
from dinkdata.contracts.frames import FRAMES, FrameRow
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.highlights import Highlights
from dinkdata.players.stage import run_players
from dinkdata.run.pipeline import run_stages
from dinkdata.run.stages import STAGES, RunInputError, default_run_id, open_run
from dinkdata.video.reader import VideoReader
from tests.court.cameras import CAMERA_ID, camera_json
from tests.fixtures.ffmpeg_clips import needs_ffmpeg
from tests.players.test_stage import CAMERA, Detector, pose, quiet, to_court

VIDEO_ID = "v_5eed00000000aa01"


def write_inputs(root: Path, clip: Path, *, uploaded_at: datetime | None = None) -> dict:
    videos, cameras, folder = root / "videos", root / "cameras", root / "r2"
    videos.mkdir()
    (videos / f"{VIDEO_ID}.mp4").write_bytes(clip.read_bytes())
    with VideoReader(clip) as reader:
        rows = [FrameRow(frame=i, t=float(t), dropped_before=0, duplicate=False)
                for i, t in enumerate(reader.times)]  # fmt: skip
    FRAMES.write(FRAMES.table(rows), videos / f"{VIDEO_ID}.frames.parquet")
    (cameras / CAMERA_ID / "v1").mkdir(parents=True)
    (cameras / CAMERA_ID / "v1" / "camera.json").write_text(
        json.dumps(camera_json((0.0, 0.0, 0.0), (0.0, 0.0, 30.0)))
    )
    (folder / "catalog").mkdir(parents=True)
    row = CatalogRow(
        video_id=VIDEO_ID, facility_id="f_5eed00000000ca21", camera_id=CAMERA_ID,
        uploaded_at=uploaded_at, duration_s=60.0, fps_nominal=30.0, size_bytes=1000,
        setup="dtl_low", split="dev", fetched=True, notes=None,
    )  # fmt: skip
    CATALOG.write(CATALOG.table([row]), folder / "catalog" / "catalog.parquet")
    return {"folder": folder, "videos": videos, "cameras": cameras}


def opened(paths: dict, **kwargs):
    args = {"camera_id": None, "render": False, "use_ball": True, "log": quiet} | kwargs
    return open_run(VIDEO_ID, "r1", **paths, **args)


def test_the_camera_and_the_card_date_come_from_the_catalog(synthetic_clip, tmp_path):
    paths = write_inputs(tmp_path, synthetic_clip, uploaded_at=datetime(2026, 5, 4, 18, tzinfo=UTC))
    ctx = opened(paths)
    assert ctx.camera.camera_id == CAMERA_ID
    assert ctx.recorded_on == date(2026, 5, 4)
    assert ctx.out == paths["folder"] / "runs" / "r1" / VIDEO_ID
    assert ctx.bucket_prefix == f"runs/r1/{VIDEO_ID}"


def test_a_hand_download_has_no_card_date(synthetic_clip, tmp_path):
    assert opened(write_inputs(tmp_path, synthetic_clip)).recorded_on is None


def test_a_missing_video_or_camera_is_refused_with_what_to_do(synthetic_clip, tmp_path):
    paths = write_inputs(tmp_path, synthetic_clip)
    for name in ("mp4", "frames.parquet"):
        uncatalogued = paths["videos"] / f"v_5eed00000000aa02.{name}"
        uncatalogued.write_bytes((paths["videos"] / f"{VIDEO_ID}.{name}").read_bytes())
    with pytest.raises(RunInputError, match="pass --camera"):
        open_run("v_5eed00000000aa02", "r1", **paths, camera_id=None, render=False,
                 use_ball=True, log=quiet)  # fmt: skip
    with pytest.raises(RunInputError, match="c_5eed000000000bad"):
        opened(paths, camera_id="c_5eed000000000bad")
    (paths["videos"] / f"{VIDEO_ID}.mp4").unlink()
    with pytest.raises(RunInputError, match=f"{VIDEO_ID}.mp4 is missing"):
        opened(paths)


def test_a_run_id_that_cant_be_a_folder_name_is_refused(synthetic_clip, tmp_path):
    paths = write_inputs(tmp_path, synthetic_clip)
    with pytest.raises(RunInputError, match="run id"):
        open_run(VIDEO_ID, "../up", **paths, camera_id=None, render=False, use_ball=True,
                 log=quiet)  # fmt: skip


def test_the_default_run_id_is_the_date_and_a_commit_or_local():
    run_id = default_run_id(date(2026, 12, 9))
    assert run_id.startswith("20261209-")
    assert len(run_id) > len("20261209-")


def test_the_stage_list_writes_the_game_log_and_reels_after_players(synthetic_clip, tmp_path):
    """The real players stage needs RF-DETR, so this writes players.parquet with fakes first."""
    ctx = opened(write_inputs(tmp_path, synthetic_clip))
    run_players(ctx.video, ctx.frames, CAMERA, ctx.out, detect=Detector(), pose=pose,
                to_court=to_court, log=quiet)  # fmt: skip
    lines: list[str] = []
    run_stages(STAGES, ctx, out=ctx.out, log=lines.append)
    log = load(EventLog, ctx.out / "events.json")
    highlights = load(Highlights, ctx.out / "highlights.json")
    assert log.games and log.games[0].rallies
    assert {r.player_id for r in highlights.reels} == {"p1", "p2", "p3", "p4"}
    assert any(line.startswith("players: ") and "already there" in line for line in lines)
    assert any(line.startswith("ball: not built yet") for line in lines)


def test_dink_run_writes_the_run_and_resumes_from_players(synthetic_clip, tmp_path):
    from typer.testing import CliRunner

    from dinkdata.cli import app

    paths = write_inputs(tmp_path, synthetic_clip)
    out = paths["folder"] / "runs" / "r1" / VIDEO_ID
    frames = FRAMES.read(paths["videos"] / f"{VIDEO_ID}.frames.parquet")
    video = paths["videos"] / f"{VIDEO_ID}.mp4"
    run_players(video, frames, CAMERA, out, detect=Detector(), pose=pose, to_court=to_court,
                log=quiet)  # fmt: skip
    args = ["run", VIDEO_ID, "--run-id", "r1", "--no-render", "--rally-end", "serve"]
    args += [f"--{k}={v}" for k, v in paths.items()]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert (out / "events.json").exists() and (out / "highlights.json").exists()
    assert f"Run r1 is in {out}" in result.output


def test_dink_run_says_what_is_missing_and_fails(tmp_path):
    from typer.testing import CliRunner

    from dinkdata.cli import app

    result = CliRunner().invoke(app, ["run", VIDEO_ID, "--videos", str(tmp_path)])
    assert result.exit_code == 1
    assert "is missing" in result.output
    result = CliRunner().invoke(app, ["run", VIDEO_ID, "--rally-end", "net"])
    assert result.exit_code == 1
    assert "ball or serve" in result.output


@needs_ffmpeg
def test_a_rendering_run_writes_the_reels_a_no_render_run_left_out(synthetic_clip, tmp_path):
    ctx = opened(write_inputs(tmp_path, synthetic_clip))
    run_players(ctx.video, ctx.frames, CAMERA, ctx.out, detect=Detector(), pose=pose,
                to_court=to_court, log=quiet)  # fmt: skip
    run_stages(STAGES, ctx, out=ctx.out, log=quiet)
    assert not (ctx.out / "reels").exists()
    run_stages(STAGES, replace(ctx, render=True), out=ctx.out, log=quiet)
    reels = load(Highlights, ctx.out / "highlights.json").reels
    assert all(r.mp4 is not None for r in reels)
    assert len(list((ctx.out / "reels").glob("*.mp4"))) == len(reels)
