"""`open_run` finds a run's local inputs, and the stage list runs Marti's stages end to end."""

import json
import shutil
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pytest

from dinkdata.ball import DEFAULT_TRACKER
from dinkdata.contracts.ball import BALL
from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.candidates import CANDIDATES
from dinkdata.contracts.catalog import CATALOG, CatalogRow
from dinkdata.contracts.common import load
from dinkdata.contracts.frames import FRAMES, FrameRow
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.highlights import Highlights
from dinkdata.contracts.run import STAGE_NAMES, RunRecord
from dinkdata.contracts.stats import Stats
from dinkdata.events import DEFAULT_SPOTTER, flight
from dinkdata.events.flight import WallRule, wall_rule_name
from dinkdata.events.stage import run_events
from dinkdata.events.trained import load_spotter
from dinkdata.players.stage import run_players
from dinkdata.run import stages
from dinkdata.run.pipeline import Stage, StageError, run_stages
from dinkdata.run.stages import (
    STAGES,
    RunInputError,
    check_camera,
    default_run_id,
    open_run,
    run_info,
)
from dinkdata.serves.pick import WINNER_RULE
from dinkdata.stats.compute import compute_stats
from dinkdata.stats.stage import serve_view
from dinkdata.video.reader import VideoReader
from tests.court.cameras import CAMERA_ID, camera_json
from tests.court.drawn import camera as drawn_camera
from tests.court.drawn import draw, mostly_hidden, shifted
from tests.fixtures.ffmpeg_clips import needs_ffmpeg
from tests.players.test_stage import CAMERA, Detector, pose, quiet, to_court

VIDEO_ID = "v_5eed00000000aa01"


def write_inputs(root: Path, clip: Path, *, uploaded_at: datetime | None = None) -> dict:
    videos, folder = root / "videos", root / "r2"
    cameras = folder / "cameras"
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
    paths = {"folder": folder, "videos": videos}
    tiny_model(paths, DEFAULT_TRACKER)
    return paths


def tiny_model(paths: dict, version: str) -> None:
    """An untrained ball tracker, too small to find anything."""
    from dinkdata.ball.network import HeatMapNet, NetworkConfig, save_network

    config = NetworkConfig(frames=3, height=24, width=40, channels=4)
    folder = paths["folder"] / "models" / "ball" / version
    folder.mkdir(parents=True)
    save_network(folder / "model.pt", HeatMapNet(config), config)


@pytest.fixture(scope="module")
def spotter_model(tmp_path_factory) -> Path:
    """The folder of a trained spotter that saw too little to find much."""
    from dinkdata.events.train import SpotterConfig, train
    from tests.events.silver import RUN_ID, silver_bucket

    folder = tmp_path_factory.mktemp("spotter")
    silver_bucket(folder, 2)
    return train(folder, "v1", SpotterConfig(run=RUN_ID, rounds=3), log=quiet).parent


def add_spotter(paths: dict, model: Path) -> dict:
    """Put the trained spotter in the bucket as the default version."""
    shutil.copytree(model, paths["folder"] / "models" / "spotter" / DEFAULT_SPOTTER)
    return paths


def fit_camera(paths: dict) -> dict:
    """Give the synthetic clip a calibration of its own size: a camera straight above the court
    that make_clip draws at 3.5 px a foot."""
    from tests.fixtures.make_clip import HEIGHT, ORIGIN, PX_PER_FT, WIDTH

    high = 30.0
    f = PX_PER_FT * high
    fitted = camera_json((0.0, 0.0, 0.0), (0.0, 0.0, high)) | {
        "image_size": {"width": WIDTH, "height": HEIGHT},
        "intrinsics": {"fx": f, "fy": f, "cx": ORIGIN[0], "cy": ORIGIN[1]},
    }
    path = paths["folder"] / "cameras" / CAMERA_ID / "v1" / "camera.json"
    path.write_text(json.dumps(fitted))
    return paths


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
    with pytest.raises(RunInputError, match="c_5eed000000000bad has no calibration"):
        opened(paths, camera_id="c_5eed000000000bad")
    (paths["videos"] / f"{VIDEO_ID}.mp4").unlink()
    with pytest.raises(RunInputError, match=f"{VIDEO_ID}.mp4 is missing"):
        opened(paths)


def test_the_latest_calibration_in_the_local_bucket_is_used(synthetic_clip, tmp_path):
    paths = write_inputs(tmp_path, synthetic_clip)
    cameras = paths["folder"] / "cameras" / CAMERA_ID
    newer = json.loads((cameras / "v1" / "camera.json").read_text()) | {"version": 2}
    (cameras / "v2").mkdir()
    (cameras / "v2" / "camera.json").write_text(json.dumps(newer))
    assert opened(paths).camera.version == 2


def test_an_uncalibrated_camera_stops_with_what_to_do(synthetic_clip, tmp_path):
    paths = write_inputs(tmp_path, synthetic_clip)
    path = paths["folder"] / "cameras" / CAMERA_ID / "v1" / "camera.json"
    path.write_text("{}")
    with pytest.raises(RunInputError, match=f"cameras/{CAMERA_ID}/v1/camera.json"):
        opened(paths)
    path.unlink()
    with pytest.raises(RunInputError, match=f"{CAMERA_ID} has no calibration.*docs/DATA.md"):
        opened(paths)


def test_a_game_with_no_catalog_runs_with_the_camera_flag(synthetic_clip, tmp_path):
    paths = write_inputs(tmp_path, synthetic_clip)
    (paths["folder"] / "catalog" / "catalog.parquet").unlink()
    assert opened(paths, camera_id=CAMERA_ID).camera.camera_id == CAMERA_ID
    with pytest.raises(RunInputError, match="pass --camera"):
        opened(paths)


def test_the_stage_list_is_the_contracts_and_background_comes_before_ball():
    names = [s.name for s in STAGES]
    assert tuple(names) == STAGE_NAMES
    assert names.index("background") == names.index("ball") - 1
    assert next(s for s in STAGES if s.name == "background").outputs == ("backgrounds",)


def test_players_and_ball_use_the_gpu():
    assert [s.name for s in STAGES if s.uses_gpu] == ["players", "ball"]


def test_the_run_takes_its_device_and_image_tag_from_the_machine(
    synthetic_clip, tmp_path, monkeypatch
):
    paths = write_inputs(tmp_path, synthetic_clip)
    monkeypatch.setattr(stages, "pick_device", lambda: "cuda")
    monkeypatch.setenv("DINK_IMAGE_TAG", "sha-abc1234")
    ctx = opened(paths)
    assert ctx.device == "cuda"
    info = run_info(ctx)
    assert (info.run_id, info.video_id, info.device) == ("r1", VIDEO_ID, "cuda")
    assert info.image_tag == "sha-abc1234"
    monkeypatch.setenv("DINK_IMAGE_TAG", "")
    assert run_info(ctx).image_tag is None
    monkeypatch.delenv("DINK_IMAGE_TAG")
    assert run_info(ctx).image_tag is None


def test_dink_run_records_an_unexpected_error_and_exits_non_zero(
    synthetic_clip, tmp_path, monkeypatch
):
    from typer.testing import CliRunner

    from dinkdata.cli import app

    def fail(_: object) -> None:
        raise ZeroDivisionError("oops")

    paths = write_inputs(tmp_path, synthetic_clip)
    monkeypatch.setattr(stages, "STAGES", [Stage("fake", "Robby", ("x",), fail)])
    args = ["run", VIDEO_ID, "--run-id", "r1", *(f"--{k}={v}" for k, v in paths.items())]
    assert CliRunner().invoke(app, args).exit_code != 0
    (entry,) = load(RunRecord, paths["folder"] / "runs" / "r1" / VIDEO_ID / "run.json").stages
    assert (entry.status, entry.error_type) == ("failed", "ZeroDivisionError")


def test_a_run_id_that_cant_be_a_folder_name_is_refused(synthetic_clip, tmp_path):
    paths = write_inputs(tmp_path, synthetic_clip)
    with pytest.raises(RunInputError, match="run id"):
        open_run(VIDEO_ID, "../up", **paths, camera_id=None, render=False, use_ball=True,
                 log=quiet)  # fmt: skip


def test_the_default_run_id_is_the_date_and_a_commit_or_local():
    run_id = default_run_id(date(2026, 12, 9))
    assert run_id.startswith("20261209-")
    assert len(run_id) > len("20261209-")


def test_the_stage_list_writes_the_game_log_and_reels_after_players(
    synthetic_clip, tmp_path, spotter_model
):
    """The real players stage needs RF-DETR, so this writes players.parquet with fakes first."""
    ctx = opened(fit_camera(add_spotter(write_inputs(tmp_path, synthetic_clip), spotter_model)))
    run_players(ctx.video, ctx.frames, CAMERA, ctx.out, detect=Detector(), pose=pose,
                to_court=to_court, log=quiet)  # fmt: skip
    lines: list[str] = []
    run_stages(STAGES, ctx, out=ctx.out, info=run_info(ctx), log=lines.append)
    log = load(EventLog, ctx.out / "events.json")
    highlights = load(Highlights, ctx.out / "highlights.json")
    assert log.games and log.games[0].rallies
    view = serve_view(log, ctx.camera, ctx.out / "players.parquet")
    assert load(Stats, ctx.out / "stats.json") == compute_stats(log, "r1", view)
    report = (ctx.out / "report.html").read_text(encoding="utf-8")
    photos = sum(p.crop is not None for p in log.players)
    assert photos > 0 and report.count("data:image/jpeg") == photos
    assert "Game 1" in report
    assert {r.player_id for r in highlights.reels} == {"p1", "p2", "p3", "p4"}
    assert any(line.startswith("players: ") and "already there" in line for line in lines)
    assert "events: running" in lines
    CANDIDATES.read(ctx.out / "candidates.parquet")
    assert len(BALL.read(ctx.out / "ball.parquet")) == ctx.frames.num_rows
    assert list((ctx.out / "backgrounds").iterdir())

    # A run from before the copy was kept makes it on its own, with the stages after it.
    copy = ctx.out / "rallies_stage.json"
    kept = copy.read_bytes()
    copy.unlink()
    lines.clear()
    run_stages(STAGES, ctx, out=ctx.out, info=run_info(ctx), log=lines.append)
    assert "rallies: running" in lines and "events: running" in lines
    assert "ball: running" not in lines
    assert copy.read_bytes() == kept
    assert load(EventLog, ctx.out / "events.json") == log


def test_dink_run_writes_the_run_and_resumes_from_players(synthetic_clip, tmp_path, spotter_model):
    from typer.testing import CliRunner

    from dinkdata.cli import app

    paths = fit_camera(add_spotter(write_inputs(tmp_path, synthetic_clip), spotter_model))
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


def court_video(root: Path, camera: CameraCalibration, picture: np.ndarray) -> dict:
    """`write_inputs` with a still video of `picture` and `camera` as its calibration."""
    import cv2

    clip = root / "court.mp4"
    height, width = picture.shape[:2]
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter.fourcc(*"mp4v"), 30, (width, height))
    for _ in range(5):
        writer.write(picture[:, :, ::-1])
    writer.release()
    paths = write_inputs(root, clip)
    (paths["folder"] / "cameras" / CAMERA_ID / "v1" / "camera.json").write_text(
        camera.model_dump_json(by_alias=True)
    )
    return paths


def test_the_camera_check_flags_a_moved_camera_and_passes_one_that_fits(tmp_path):
    camera, picture = drawn_camera("dtl_high"), draw("dtl_high")
    for name, seen, flagged in (("fits", picture, False), ("moved", shifted(picture, 6, 0), True)):
        (tmp_path / name).mkdir()
        lines: list[str] = []
        flag = check_camera(opened(court_video(tmp_path / name, camera, seen), log=lines.append))
        assert (flag is not None) == flagged
        assert len(lines) == 1 and ("CAMERA MOVED?" in lines[0]) == flagged


def test_the_camera_check_says_when_the_video_has_another_size(synthetic_clip, tmp_path):
    lines: list[str] = []
    assert check_camera(opened(write_inputs(tmp_path, synthetic_clip), log=lines.append)) is None
    assert len(lines) == 1 and "can't check" in lines[0] and "1920x1080" in lines[0]


def test_the_camera_check_leaves_an_unreadable_video_to_the_stages(synthetic_clip, tmp_path):
    """A run of stages that don't read the video must not fail on it."""
    paths = write_inputs(tmp_path, synthetic_clip)
    for broken in (synthetic_clip.read_bytes()[:2000], b"not a video"):
        (paths["videos"] / f"{VIDEO_ID}.mp4").write_bytes(broken)
        lines: list[str] = []
        assert check_camera(opened(paths, log=lines.append)) is None
        assert len(lines) == 1 and "can't read the video" in lines[0]


@pytest.mark.parametrize("error", [ValueError, np.linalg.LinAlgError, IndexError])
def test_an_error_in_the_camera_check_is_logged_and_never_raised(tmp_path, monkeypatch, error):
    def fail(*_: object) -> None:
        raise error("no fit")

    monkeypatch.setattr(stages, "check_lines", fail)
    lines: list[str] = []
    paths = court_video(tmp_path, drawn_camera("dtl_high"), draw("dtl_high"))
    assert check_camera(opened(paths, log=lines.append)) is None
    assert len(lines) == 1 and "can't check" in lines[0] and "no fit" in lines[0]


def test_any_error_from_reading_the_video_is_logged_and_never_raised(
    synthetic_clip, tmp_path, monkeypatch
):
    def fail(*_: object) -> None:
        raise IndexError("no such frame")

    monkeypatch.setattr(stages, "median_picture", fail)
    lines: list[str] = []
    paths = write_inputs(tmp_path, synthetic_clip)
    assert check_camera(opened(paths, log=lines.append)) is None
    assert len(lines) == 1 and "can't read the video" in lines[0]
    assert "IndexError: no such frame" in lines[0]


def test_dink_run_skips_the_camera_check_when_no_stage_runs(tmp_path, monkeypatch):
    """The check reads the whole video, so a run that is already done doesn't pay for it."""
    from typer.testing import CliRunner

    from dinkdata.cli import app

    paths = court_video(tmp_path, drawn_camera("dtl_high"), shifted(draw("dtl_high"), 6, 0))

    def write(ctx: stages.RunContext) -> None:
        (ctx.out / "x").write_text("done")

    fake = Stage("fake", "Robby", ("x",), write)
    monkeypatch.setattr(stages, "STAGES", [fake, Stage("later", "Robby", ("y",), None)])
    args = ["run", VIDEO_ID, "--run-id", "r1", *(f"--{k}={v}" for k, v in paths.items())]
    outputs = [CliRunner().invoke(app, [*args, *more]).output
               for more in ([], [], ["--stages", "later"], ["--force"])]  # fmt: skip
    assert [("CAMERA MOVED?" in o) for o in outputs] == [True, False, False, True]


def test_a_failing_run_still_ends_with_the_moved_camera(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from dinkdata.cli import app

    def fail(_: object) -> None:
        raise StageError("the stage broke")

    paths = court_video(tmp_path, drawn_camera("dtl_high"), shifted(draw("dtl_high"), 6, 0))
    monkeypatch.setattr(stages, "STAGES", [Stage("fake", "Robby", ("x",), fail)])
    args = ["run", VIDEO_ID, "--run-id", "r1", *(f"--{k}={v}" for k, v in paths.items())]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    assert "CAMERA MOVED?" in result.output.split("the stage broke")[1]


@pytest.mark.parametrize(
    ("change", "said"),
    [(lambda p: shifted(p, 6, 0), "CAMERA MOVED?"), (mostly_hidden, "may have moved")],
    ids=["moved", "can't tell"],
)
def test_dink_run_repeats_the_camera_report_and_still_finishes(tmp_path, monkeypatch, change, said):
    from typer.testing import CliRunner

    from dinkdata.cli import app

    paths = court_video(tmp_path, drawn_camera("dtl_high"), change(draw("dtl_high")))
    ran: list[str] = []
    monkeypatch.setattr(stages, "STAGES", [Stage("fake", "Robby", (), lambda _: ran.append("x"),
                                                 complete=lambda _: False)])  # fmt: skip
    args = ["run", VIDEO_ID, "--run-id", "r1", *(f"--{k}={v}" for k, v in paths.items())]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert ran == ["x"]
    assert said in result.output.split("fake: running")[0]
    assert said in result.output.split("Run r1 is in")[1]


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
def test_a_rendering_run_writes_the_reels_a_no_render_run_left_out(
    synthetic_clip, tmp_path, spotter_model
):
    ctx = opened(fit_camera(add_spotter(write_inputs(tmp_path, synthetic_clip), spotter_model)))
    run_players(ctx.video, ctx.frames, CAMERA, ctx.out, detect=Detector(), pose=pose,
                to_court=to_court, log=quiet)  # fmt: skip
    run_stages(STAGES, ctx, out=ctx.out, info=run_info(ctx), log=quiet)
    assert not (ctx.out / "reels").exists()
    run_stages(STAGES, replace(ctx, render=True), out=ctx.out, info=run_info(ctx), log=quiet)
    reels = load(Highlights, ctx.out / "highlights.json").reels
    assert all(r.mp4 is not None for r in reels)
    assert len(list((ctx.out / "reels").glob("*.mp4"))) == len(reels)


@needs_ffmpeg
def test_reels_copied_from_another_run_are_made_again_under_this_run(
    synthetic_clip, tmp_path, spotter_model
):
    """highlights.json holds bucket paths, so a copied one points at the old run's reels."""
    paths = fit_camera(add_spotter(write_inputs(tmp_path, synthetic_clip), spotter_model))
    ctx = opened(paths, render=True)
    run_players(ctx.video, ctx.frames, CAMERA, ctx.out, detect=Detector(), pose=pose,
                to_court=to_court, log=quiet)  # fmt: skip
    run_stages(STAGES, ctx, out=ctx.out, info=run_info(ctx), log=quiet)
    copy = replace(ctx, run_id="r2", out=paths["folder"] / "runs" / "r2" / VIDEO_ID)
    shutil.copytree(ctx.out, copy.out)
    run_stages(STAGES, copy, out=copy.out, info=run_info(copy), log=quiet)
    reels = load(Highlights, copy.out / "highlights.json").reels
    assert reels and all(r.mp4 and r.mp4.path.startswith("runs/r2/") for r in reels)


OTHER_TRACKER = "v1"
"""A version that isn't the default."""


@pytest.mark.parametrize("option", [[], ["--ball-tracker", "v9"]], ids=["default", "v9"])
def test_a_missing_ball_model_stops_dink_run_and_says_how_to_get_it(
    synthetic_clip, tmp_path, option
):
    from typer.testing import CliRunner

    from dinkdata.cli import app

    paths = fit_camera(write_inputs(tmp_path, synthetic_clip))
    shutil.rmtree(paths["folder"] / "models")
    args = ["run", VIDEO_ID, "--run-id", "r1", *option]
    result = CliRunner().invoke(app, [*args, *(f"--{k}={v}" for k, v in paths.items())])
    assert result.exit_code == 1
    message = " ".join(result.output.split())
    version = option[1] if option else DEFAULT_TRACKER
    assert f"rclone copy r2:dinkdata/models/ball/{version} " in message
    assert "players: running" not in message
    out = paths["folder"] / "runs" / "r1" / VIDEO_ID
    assert load(RunRecord, out / "run.json").stages == []


def test_a_run_that_doesnt_track_the_ball_needs_no_ball_model(
    synthetic_clip, tmp_path, monkeypatch
):
    """Stages named without ball, and a run that goes on after its ball is tracked."""
    from typer.testing import CliRunner

    from dinkdata.cli import app

    paths = fit_camera(write_inputs(tmp_path, synthetic_clip))

    def write_later(ctx: stages.RunContext) -> None:
        (ctx.out / "later.txt").write_text("done")

    later = Stage("later", "Marti", ("later.txt",), write_later)
    ball_stages = [s for s in STAGES if s.name in ("background", "ball")]
    monkeypatch.setattr(stages, "STAGES", [*ball_stages, later])

    def run(*option: str) -> tuple[int, str]:
        args = ["run", VIDEO_ID, "--run-id", "r1", *option]
        result = CliRunner().invoke(app, [*args, *(f"--{k}={v}" for k, v in paths.items())])
        return result.exit_code, result.output

    assert run("--stages", "background,ball")[0] == 0
    shutil.rmtree(paths["folder"] / "models")
    code, output = run()
    assert code == 0 and "later: running" in output and "ball: running" not in output
    assert run("--stages", "later")[0] == 0
    for option in (["--force"], ["--stages", "ball"], ["--ball-tracker", OTHER_TRACKER]):
        code, output = run(*option)
        assert code == 1 and "rclone copy" in output, option


@pytest.mark.parametrize("name", ["../v1", "rules"])
def test_a_ball_tracker_name_that_isnt_a_version_is_refused(synthetic_clip, tmp_path, name):
    paths = write_inputs(tmp_path, synthetic_clip)
    with pytest.raises(RunInputError, match="must be a trained version such as v1, not"):
        opened(paths, ball_tracker=name)


def ball_lines(paths: dict, force: bool = False, **kwargs) -> list[str]:
    """What the ball stage says when `dink run` reaches it."""
    lines: list[str] = []
    ctx = opened(paths, log=lines.append, **kwargs)
    ball_stages = [s for s in STAGES if s.name in ("background", "ball")]
    info = replace(run_info(ctx), device="mps")
    run_stages(ball_stages, ctx, out=ctx.out, info=info, force=force, log=lines.append)
    return [line for line in lines if line.startswith("ball: ")]


def test_the_ball_tracker_option_picks_the_tracker_and_changing_it_tracks_again(
    synthetic_clip, tmp_path
):
    paths = fit_camera(write_inputs(tmp_path, synthetic_clip))
    tiny_model(paths, OTHER_TRACKER)
    skipped = ["ball: ball.parquet already there, skipped"]
    started = ["ball: running", f"ball: using the trained tracker {DEFAULT_TRACKER}"]
    assert ball_lines(paths)[:2] == started
    record = load(RunRecord, paths["folder"] / "runs" / "r1" / VIDEO_ID / "run.json")
    assert next(s.device_type for s in record.stages if s.name == "ball") == "mps"
    assert ball_lines(paths) == skipped
    other = ball_lines(paths, ball_tracker=OTHER_TRACKER)
    assert other[:2] == ["ball: running", f"ball: using the trained tracker {OTHER_TRACKER}"]
    assert other[2] == f"ball: replacing the ball of the trained tracker {DEFAULT_TRACKER}"
    assert ball_lines(paths, ball_tracker=OTHER_TRACKER) == skipped
    assert ball_lines(paths)[:2] == started
    again = ball_lines(paths, force=True)
    assert not any("replacing" in line for line in again), "the same tracker made the old ball"


@pytest.mark.parametrize("name", ["rules\n", None], ids=["named", "from before the name"])
def test_a_ball_from_the_deleted_rules_tracker_is_tracked_again(synthetic_clip, tmp_path, name):
    paths = fit_camera(write_inputs(tmp_path, synthetic_clip))
    ball_lines(paths)
    tracker = paths["folder"] / "runs" / "r1" / VIDEO_ID / "ball_tracker.txt"
    tracker.unlink() if name is None else tracker.write_text(name)
    lines = ball_lines(paths)
    assert "ball: running" in lines and "ball: replacing the ball of the rules tracker" in lines
    assert tracker.read_text() == f"{DEFAULT_TRACKER}\n"


def test_dink_run_says_whose_ball_it_keeps_and_warns_about_another(synthetic_clip, tmp_path):
    from typer.testing import CliRunner

    from dinkdata.cli import app

    paths = fit_camera(write_inputs(tmp_path, synthetic_clip))
    tiny_model(paths, OTHER_TRACKER)
    tracker = paths["folder"] / "runs" / "r1" / VIDEO_ID / "ball_tracker.txt"

    def run(stages: str, *option: str) -> str:
        args = ["run", VIDEO_ID, "--run-id", "r1", "--stages", stages, *option]
        result = CliRunner().invoke(app, [*args, *(f"--{k}={v}" for k, v in paths.items())])
        assert result.exit_code == 0, result.output
        return result.output

    message = f"ball.parquet is from the {{}}, not the trained tracker {DEFAULT_TRACKER}"
    warning = f"REAL_DETECTION_CONF is set for the trained tracker {DEFAULT_TRACKER}, not the {{}}"
    first = run("background,ball")
    assert "ball.parquet is from" not in first and "WARNING" not in first
    other = run("ball", "--ball-tracker", OTHER_TRACKER)
    assert warning.format(f"trained tracker {OTHER_TRACKER}") in other
    kept = run("background")
    assert message.format(f"trained tracker {OTHER_TRACKER}") in kept and "WARNING" in kept
    tracker.write_text("rules\n")
    kept = run("background")
    assert message.format("rules tracker") in kept and warning.format("rules tracker") in kept
    assert tracker.read_text() == "rules\n", "a run without the ball stage keeps the old ball"


@pytest.fixture
def spotter_run(synthetic_clip, tmp_path, monkeypatch, spotter_model):
    """`dink run` with only the events stage, on a made-up rally, with spotter v1 in the bucket.
    Returns the bucket's folder, the run's folder and a function that runs it."""
    from typer.testing import CliRunner

    from dinkdata.cli import app
    from tests.events.rallies import SERVE_RETURN_THIRD_NET, play, write_run

    paths = write_inputs(tmp_path, synthetic_clip)
    played = play(SERVE_RETURN_THIRD_NET, seconds=4.0)
    FRAMES.write(played.frames, paths["videos"] / f"{VIDEO_ID}.frames.parquet")
    camera = paths["folder"] / "cameras" / CAMERA_ID / "v1" / "camera.json"
    camera.write_text(played.cam.model_dump_json(by_alias=True))
    add_spotter(paths, spotter_model)
    out = write_run(paths["folder"] / "runs" / "r1" / VIDEO_ID, played)
    monkeypatch.setattr(stages, "STAGES", [s for s in STAGES if s.name == "events"])

    def run(*option: str) -> tuple[int, str]:
        args = ["run", VIDEO_ID, "--run-id", "r1", *option]
        result = CliRunner().invoke(app, [*args, *(f"--{k}={v}" for k, v in paths.items())])
        return result.exit_code, " ".join(result.output.split())

    return paths["folder"], out, run


def test_the_spotter_option_picks_the_spotter_and_changing_it_spots_again(spotter_run):
    folder, out, run = spotter_run
    skipped = "events: candidates.parquet, events.json already there, skipped"
    name = out / "event_spotter.txt"
    models = folder / "models" / "spotter"
    shutil.copytree(models / "v1", models / "v2")

    code, output = run()
    assert code == 0 and "events: using the trained spotter v1" in output, "v1 is the default"
    assert name.read_text() == "v1\n"
    by_v1 = (out / "candidates.parquet").read_bytes(), (out / "events.json").read_bytes()
    assert skipped in run()[1] and skipped in run("--spotter", "v1")[1]

    code, output = run("--spotter", "v2")
    assert code == 0 and "events: using the trained spotter v2" in output
    assert name.read_text() == "v2\n"
    assert skipped in run("--spotter", "v2")[1]

    code, output = run()
    assert code == 0 and "events: using the trained spotter v1" in output
    assert name.read_text() == "v1\n"
    again = (out / "candidates.parquet").read_bytes(), (out / "events.json").read_bytes()
    assert again == by_v1


def test_a_run_from_the_deleted_rule_spotter_spots_the_events_again(spotter_run):
    """The rules wrote candidates.parquet and events.json, and no event_spotter.txt."""
    _, out, run = spotter_run
    assert run()[0] == 0
    (out / "event_spotter.txt").unlink()

    code, output = run()

    assert code == 0 and "events: using the trained spotter v1" in output
    assert (out / "event_spotter.txt").read_text() == "v1\n"


def test_an_old_run_without_the_copy_stops_at_the_events_stage_and_says_what_to_do(spotter_run):
    _, out, run = spotter_run
    (out / "rallies_stage.json").unlink()
    before = (out / "events.json").read_bytes()

    code, output = run("--stages", "events")

    assert code == 1 and "events: running" not in output
    assert "--stages rallies,events,stats,report,highlights" in output
    assert (out / "events.json").read_bytes() == before
    assert not (out / "candidates.parquet").exists()


def test_a_missing_spotter_stops_dink_run_and_says_how_to_get_it(spotter_run):
    folder, out, run = spotter_run
    shutil.rmtree(folder / "models" / "spotter")
    code, output = run()
    assert code == 1
    assert "rclone copy r2:dinkdata/models/spotter/v1 " in output
    assert "events: running" not in output and not (out / "candidates.parquet").exists()


def test_a_spotter_from_another_scikit_learn_stops_dink_run_and_says_what_to_do(spotter_run):
    folder, out, run = spotter_run
    record = folder / "models" / "spotter" / "v1" / "training.json"
    record.write_text(json.dumps(json.loads(record.read_text()) | {"scikit_learn": "1.0.0"}))
    code, output = run("--spotter", "v1")
    assert code == 1
    assert "was made with scikit-learn 1.0.0" in output and "dink events train" in output
    assert "events: running" not in output and not (out / "candidates.parquet").exists()


def test_dink_run_says_whose_events_it_keeps(spotter_run, monkeypatch):
    _, out, run = spotter_run
    later = Stage("later", "Marti", (), lambda ctx: None)
    monkeypatch.setattr(stages, "STAGES", [*stages.STAGES, later])
    message = "events.json is from the {}, not the {}. Add events to --stages"
    assert run("--stages", "events")[0] == 0
    kept = run("--stages", "later", "--spotter", "v2")[1]
    assert message.format("trained spotter v1", "trained spotter v2") in kept
    assert "events.json is from" not in run("--stages", "later")[1]
    (out / "event_spotter.txt").unlink()
    assert message.format("rule spotter", "trained spotter v1") in run("--stages", "later")[1]


def test_dink_run_writes_what_the_viterbi_decoder_wrote(spotter_run, tmp_path):
    """The same files, byte for byte, as `run_events` gives on its own."""
    folder, out, run = spotter_run
    alone = tmp_path / "alone"
    shutil.copytree(out, alone)
    ctx = open_run(
        VIDEO_ID, "r1", folder=folder, videos=folder.parent / "videos", camera_id=None,
        render=False, use_ball=True, log=quiet,
    )  # fmt: skip
    trained = load_spotter(ctx.spotter_model)
    run_events(alone, ctx.frames, ctx.camera, spotter=trained, winner_rule=WINNER_RULE, log=quiet)

    code, output = run()

    assert code == 0 and "events: using the viterbi decoder" in output
    for name in ("candidates.parquet", "events.json"):
        assert (out / name).read_bytes() == (alone / name).read_bytes()
    new = {p.name for p in out.iterdir()} - {p.name for p in alone.iterdir()}
    names = {"event_spotter.txt", "rally_decoder.txt", "winner_rule.txt", "wall_rule.txt"}
    assert new == {*names, "run.json"}


@pytest.fixture(params=["greedy\n", None], ids=["named", "from before #325"])
def old_greedy_run(request, spotter_run):
    """A run whose events are from the deleted greedy decoder. Its rally_decoder.txt says so, or is
    missing. Its events.json is another file than the decoder writes now, which is returned too."""
    _, out, run = spotter_run
    assert run()[0] == 0
    now = (out / "events.json").read_bytes()
    shutil.copy(out / "rallies_stage.json", out / "events.json")
    assert (out / "events.json").read_bytes() != now
    name = out / "rally_decoder.txt"
    name.unlink() if request.param is None else name.write_text(request.param)
    return out, run, now


def test_an_old_greedy_run_makes_its_events_again(old_greedy_run):
    out, run, now = old_greedy_run

    code, output = run()

    assert code == 0 and "events: using the viterbi decoder" in output
    assert (out / "events.json").read_bytes() == now
    assert (out / "rally_decoder.txt").read_text() == "viterbi\n"
    assert "events: candidates.parquet, events.json already there, skipped" in run()[1]


def test_an_old_greedy_run_without_the_events_stage_says_whose_events_it_keeps(
    old_greedy_run, monkeypatch
):
    out, run, _ = old_greedy_run
    later = Stage("later", "Marti", (), lambda ctx: None)
    monkeypatch.setattr(stages, "STAGES", [*stages.STAGES, later])
    before = {p.name: p.read_bytes() for p in out.iterdir() if p.name != "run.json"}

    code, output = run("--stages", "later")

    assert code == 0
    assert "events.json is from the greedy decoder, not the viterbi decoder. Add events" in output
    assert {p.name: p.read_bytes() for p in out.iterdir() if p.name != "run.json"} == before


RULE = "WinnerRule(first='serves', ball_min_conf=0.9, clear_gap_s=10.0)"
"""The rule #272 chose on dev, as `dink run` names it."""


def test_dink_run_picks_the_winners_with_the_rule_and_names_it(spotter_run):
    _, out, run = spotter_run

    code, output = run()

    assert code == 0 and f"winners picked with {RULE}" in output
    assert (out / "winner_rule.txt").read_text() == f"{RULE}\n"
    assert "events: candidates.parquet, events.json already there, skipped" in run()[1]


@pytest.fixture(params=[RULE.replace("0.9", "0.6"), None], ids=["another rule", "no rule"])
def old_winners_run(request, spotter_run):
    """A run whose winners are from another rule, or from before `dink run` had one. Also returns
    how `dink run` names them."""
    _, out, run = spotter_run
    assert run()[0] == 0
    name = out / "winner_rule.txt"
    name.unlink() if request.param is None else name.write_text(f"{request.param}\n")
    return out, run, request.param or "no winner rule"


def test_a_run_with_winners_from_another_rule_makes_its_events_again(old_winners_run):
    out, run, _ = old_winners_run

    code, output = run()

    assert code == 0 and f"winners picked with {RULE}" in output
    assert (out / "winner_rule.txt").read_text() == f"{RULE}\n"


def test_a_run_without_the_events_stage_says_whose_winners_it_keeps(old_winners_run, monkeypatch):
    out, run, old = old_winners_run
    later = Stage("later", "Marti", (), lambda ctx: None)
    monkeypatch.setattr(stages, "STAGES", [*stages.STAGES, later])
    before = {p.name: p.read_bytes() for p in out.iterdir() if p.name != "run.json"}

    code, output = run("--stages", "later")

    assert code == 0
    assert f"the winners in events.json are from {old}, not {RULE}. Add events" in output
    assert {p.name: p.read_bytes() for p in out.iterdir() if p.name != "run.json"} == before


WALLS = wall_rule_name(WallRule())
"""The wall rule of #352, as `dink run --wall-rule` names it in its file."""
SKIPPED = "events: candidates.parquet, events.json already there, skipped"


def made(out: Path) -> dict[str, bytes]:
    """Every file of the run but its record, which holds times."""
    return {p.name: p.read_bytes() for p in out.iterdir() if p.name != "run.json"}


def test_dink_run_has_no_wall_rule_unless_asked(spotter_run):
    _, out, run = spotter_run

    code, output = run()

    assert code == 0 and "ends at a wall" not in output
    assert (out / "wall_rule.txt").read_text() == "no wall rule\n"


def test_the_wall_rule_option_passes_the_rule_and_names_it(spotter_run, tmp_path):
    """The same files, byte for byte, as `run_events` gives with the rule."""
    folder, out, run = spotter_run
    alone = tmp_path / "alone"
    shutil.copytree(out, alone)
    ctx = open_run(
        VIDEO_ID, "r1", folder=folder, videos=folder.parent / "videos", camera_id=None,
        render=False, use_ball=True, log=quiet, wall_rule=WallRule(),
    )  # fmt: skip
    trained = load_spotter(ctx.spotter_model)
    run_events(
        alone, ctx.frames, ctx.camera, spotter=trained, winner_rule=WINNER_RULE,
        wall_rule=WallRule(), log=quiet,
    )  # fmt: skip

    code, output = run("--wall-rule")

    assert code == 0 and f"ends at a wall read with {WallRule()}" in output
    assert (out / "wall_rule.txt").read_text() == f"{WALLS}\n"
    for name in ("candidates.parquet", "events.json"):
        assert (out / name).read_bytes() == (alone / name).read_bytes()


def test_changing_the_wall_rule_makes_the_events_again(spotter_run):
    _, out, run = spotter_run
    assert run()[0] == 0
    off = made(out)

    code, output = run("--wall-rule")
    assert code == 0 and "events: running" in output
    assert (out / "wall_rule.txt").read_text() == f"{WALLS}\n"
    assert SKIPPED in run("--wall-rule")[1]

    code, output = run()
    assert code == 0 and "events: running" in output
    assert made(out) == off
    assert SKIPPED in run()[1]


def test_a_run_with_other_wall_settings_makes_its_events_again(spotter_run):
    _, out, run = spotter_run
    assert run("--wall-rule")[0] == 0
    (out / "wall_rule.txt").write_text(WALLS.replace("0.7", "0.8") + "\n")

    code, output = run("--wall-rule")

    assert code == 0 and "events: running" in output
    assert (out / "wall_rule.txt").read_text() == f"{WALLS}\n"


@pytest.mark.parametrize(
    ("number", "value", "named"),
    [
        ("AIR", 0.3, "AIR=0.3"),
        ("START_SD", np.array([8.0, 9.0, 2.5]), "START_SD=[8.0, 9.0, 2.5]"),
        ("DRAWS", 2000, "DRAWS=2000"),
    ],
)
def test_a_change_to_a_fixed_number_of_the_flight_makes_the_events_again(
    spotter_run, monkeypatch, number, value, named
):
    """These numbers aren't settings of the rule, but they decide the ends too (#363)."""
    _, out, run = spotter_run
    assert run("--wall-rule")[0] == 0
    monkeypatch.setattr(flight, number, value)

    code, output = run("--wall-rule")

    assert code == 0 and "events: running" in output
    assert named in (out / "wall_rule.txt").read_text()
    assert SKIPPED in run("--wall-rule")[1]


def test_a_run_from_before_the_wall_rule_stays_finished(spotter_run):
    _, out, run = spotter_run
    assert run()[0] == 0
    (out / "wall_rule.txt").unlink()
    before = made(out)

    code, output = run()

    assert code == 0 and SKIPPED in output
    assert made(out) == before


@pytest.mark.parametrize(
    ("made_with", "asked", "message"),
    [
        (
            "--no-wall-rule",
            "--wall-rule",
            f"read with no wall rule, but this run asks for {WALLS}. Add",
        ),
        (
            "--wall-rule",
            "--no-wall-rule",
            f"read with {WALLS}, but this run asks for no wall rule. Add",
        ),
    ],
    ids=["made without", "made with"],
)
def test_a_run_without_the_events_stage_says_which_wall_rule_its_events_have(
    spotter_run, monkeypatch, made_with, asked, message
):
    _, out, run = spotter_run
    later = Stage("later", "Marti", (), lambda ctx: None)
    monkeypatch.setattr(stages, "STAGES", [*stages.STAGES, later])
    assert run("--stages", "events", made_with)[0] == 0
    before = made(out)

    code, output = run("--stages", "later", asked)

    assert code == 0 and message in output
    assert made(out) == before
    assert "wall rule" not in run("--stages", "later", made_with)[1]


@pytest.mark.parametrize("name", ["../v1", "trees", "rules"])
def test_a_spotter_name_that_isnt_a_version_is_refused(synthetic_clip, tmp_path, name):
    paths = write_inputs(tmp_path, synthetic_clip)
    with pytest.raises(RunInputError, match="must be a trained version such as v1, not"):
        opened(paths, spotter=name)
