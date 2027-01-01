"""The stages of `dink run`, in order, and what each one gets (DESIGN 5). Shared by both owners.

| Stage | Owner | Writes, in runs/{run_id}/{video_id}/ |
|---|---|---|
| players | Marti | players.parquet, crops/ |
| background | Robby | backgrounds/ |
| ball | Robby | ball.parquet, ball_tracker.txt |
| rallies | Marti | rallies_stage.json and events.json, both with rallies, winners and no events |
| events | Robby | candidates.parquet, and events.json again with events and end reasons |
| stats | Robby | stats.json |
| report | Robby | report.html |
| highlights | Marti | highlights.json, reels/ |

A stage not built yet has `run=None`. Robby's stages fill their slots with functions that take
the same `RunContext`. The events stage reads the rallies from rallies_stage.json, which it never
changes. It may move a rally's start to a clear serve just before it (#322), and keeps the end
(#214). It picks each rally's winner from the serves and the ball with `WINNER_RULE` (#272), which
can also change the rally's confidence. Highlights runs last, so the reels cut the final rallies.

A run from before rallies_stage.json was kept makes its rallies again. When `--stages` leaves the
rallies stage out, `check_rallies` stops such a run before the events stage.

Before the first stage that runs, `check_model` stops the run if the ball stage will run without
its model, or the events stage without a spotter it can load. Then `check_camera` compares
the calibration with the video's paint. It reports a camera that moved, or that it can't tell
about, and never stops the run.

The events stage uses a trained spotter, `DEFAULT_SPOTTER` unless the run names another, and writes
`event_spotter.txt` with its version. A run that goes on with another version spots the events
again. So does a run whose events are from the deleted rule spotter, which wrote no such file.

The rally decoder turns the candidates into events, and its name, `DECODER`, goes in
`rally_decoder.txt`. A run whose events are from the deleted greedy decoder (#326) makes them again.
Its file says `greedy`, or is missing in a run from before #325.

`winner_rule.txt` has the rule that picked the winners. A run with another rule there, or without
the file, makes its events again.

`dink run --wall-rule` reads ends at a wall from the ball's flight (#352). It is off unless a run
asks for it, until both owners have seen the dev read of #355. `wall_rule.txt` has the rule with the
fixed numbers it uses, or says `no wall rule`. A run without that file had none. A run that asks for
something else than the file has makes its events again.

`ball_tracker.txt` names the version of the tracker that made ball.parquet. A run that goes on with
another version tracks the ball again. So does a run whose ball is from the deleted rules tracker,
which wrote `rules` there, or nothing before the file existed.

`open_run` gathers the inputs from local folders only. The prototype's `dink run` never reads
R2 (docs/DATA.md). The calibration comes from `cameras/` in the local copy of the bucket, through
the lookup `dink eval` uses, so a run and its eval agree on the camera. `run_info` gathers what
run.json says about the run itself.
"""

import os
import re
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import pyarrow as pa
from pydantic import TypeAdapter, ValidationError

from dinkdata.ball import DEFAULT_TRACKER
from dinkdata.ball.background import run_background
from dinkdata.ball.heatmap import MODEL_FILE, MODELS, VERSION, run_trained_ball
from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.catalog import CATALOG, CatalogRow
from dinkdata.contracts.common import RunId, load
from dinkdata.contracts.frames import FRAMES
from dinkdata.contracts.highlights import Highlights
from dinkdata.contracts.run import DeviceType
from dinkdata.court.calibration import (
    CalibrationFileError,
    CatalogError,
    camera_for_video,
    latest_calibration,
)
from dinkdata.court.moved import check_lines
from dinkdata.data.folder import FolderStore
from dinkdata.events import DECODER, DEFAULT_SPOTTER
from dinkdata.events import trained as spotters
from dinkdata.events.flight import WallRule, wall_rule_name
from dinkdata.events.stage import CANDIDATES_FILE, run_events
from dinkdata.highlights.stage import HIGHLIGHTS_FILE, REELS, run_highlights
from dinkdata.players.stage import (
    BALL_FILE,
    EVENTS_FILE,
    PLAYERS_FILE,
    RALLIES_FILE,
    Log,
    run_players,
    run_rallies,
)
from dinkdata.report.stage import REPORT_FILE, run_report
from dinkdata.run.commit import git_commit
from dinkdata.run.device import pick_device
from dinkdata.run.pipeline import RunInfo, Stage
from dinkdata.serves.pick import WINNER_RULE
from dinkdata.stats.stage import STATS_FILE, run_stats
from dinkdata.video.median import median_picture, sample_frames

BACKGROUNDS = "backgrounds"
RULES = "rules"
"""The name old runs give the rule-based tracker, which is deleted (#222). Their ball.parquet can
still be read."""
TRACKER_FILE = "ball_tracker.txt"
SPOTTER_FILE = "event_spotter.txt"
DECODER_FILE = "rally_decoder.txt"
"""The name of the decoder that made the events."""
UNNAMED_DECODER = "greedy"
"""The decoder of a run without that file. It is deleted (#326), and until #325 it wrote no name."""
RULE_FILE = "winner_rule.txt"
"""The rule that picked the winners in the events."""
NO_RULE = "no winner rule"
"""What a run without that file had. Until #272 every rally kept the serves' winner."""
WALL_FILE = "wall_rule.txt"
"""The rule that read ends at a wall in the events (#352), with the fixed numbers it uses."""
NO_WALLS = "no wall rule"
"""What that file says without one, and what a run without the file had."""
IMAGE_TAG_VARIABLE = "DINK_IMAGE_TAG"
"""Set in the Docker image (docs/OPERATIONS.md)."""


@dataclass(frozen=True)
class RunContext:
    """What every stage gets."""

    run_id: str
    video_id: str
    out: Path
    """runs/{run_id}/{video_id}/ in the local bucket folder."""
    video: Path
    frames: pa.Table
    camera: CameraCalibration
    fps_nominal: float
    recorded_on: date | None
    """From the catalog's upload time. None when unknown, as for a hand download."""
    render: bool
    """Whether the highlights stage renders reel MP4s."""
    use_ball: bool
    """Whether rallies end at the ball, or always at the next serve formation."""
    device: DeviceType
    """The machine's best device, for a stage that runs a model. The player models pick the
    same one themselves."""
    log: Log
    ball_tracker: str
    """The version of the trained tracker."""
    ball_model: Path
    """That tracker's file. `check_model` says when it is missing."""
    spotter: str
    """The version of the trained event spotter."""
    spotter_model: Path
    """That spotter's file. `check_model` says when it can't be used."""
    wall_rule: WallRule | None
    """How to read an end at a wall from the ball's flight. None leaves that end empty."""

    @property
    def bucket_prefix(self) -> str:
        return f"runs/{self.run_id}/{self.video_id}"


def _players(ctx: RunContext) -> None:
    run_players(ctx.video, ctx.frames, ctx.camera, ctx.out, log=ctx.log)


def _background(ctx: RunContext) -> None:
    run_background(ctx.video, ctx.frames, ctx.out / BACKGROUNDS, log=ctx.log)


def _tracker_name(tracker: str) -> str:
    return "rules tracker" if tracker == RULES else f"trained tracker {tracker}"


def _ball(ctx: RunContext) -> None:
    backgrounds, out = ctx.out / BACKGROUNDS, ctx.out / BALL_FILE
    ctx.log(f"ball: using the {_tracker_name(ctx.ball_tracker)}")
    if out.exists() and not _same_tracker(ctx):
        ctx.log(f"ball: replacing the ball of the {_tracker_name(_ball_from(ctx))}")
    run_trained_ball(
        ctx.video,
        ctx.frames,
        ctx.camera,
        backgrounds,
        out,
        ctx.ball_model,
        device=ctx.device,
        log=ctx.log,
    )
    (ctx.out / TRACKER_FILE).write_text(f"{ctx.ball_tracker}\n")


def _rallies(ctx: RunContext) -> None:
    run_rallies(
        ctx.video_id,
        ctx.frames,
        ctx.camera,
        ctx.fps_nominal,
        ctx.out,
        video=ctx.video,
        use_ball=ctx.use_ball,
        log=ctx.log,
    )


def _spotter_name(spotter: str | None) -> str:
    return "rule spotter" if spotter is None else f"trained spotter {spotter}"


def _events(ctx: RunContext) -> None:
    ctx.log(f"events: using the {_spotter_name(ctx.spotter)}")
    spotter = spotters.load_spotter(ctx.spotter_model)
    ctx.log(f"events: using the {DECODER} decoder")
    run_events(
        ctx.out,
        ctx.frames,
        ctx.camera,
        spotter=spotter,
        winner_rule=WINNER_RULE,
        wall_rule=ctx.wall_rule,
        log=ctx.log,
    )
    (ctx.out / SPOTTER_FILE).write_text(f"{ctx.spotter}\n")
    (ctx.out / DECODER_FILE).write_text(f"{DECODER}\n")
    (ctx.out / RULE_FILE).write_text(f"{WINNER_RULE}\n")
    (ctx.out / WALL_FILE).write_text(f"{_wall_name(ctx)}\n")


def _stats(ctx: RunContext) -> None:
    run_stats(
        ctx.out / EVENTS_FILE,
        ctx.out / STATS_FILE,
        run_id=ctx.run_id,
        camera=ctx.camera,
        players=ctx.out / PLAYERS_FILE,
        log=ctx.log,
    )


def _report(ctx: RunContext) -> None:
    run_report(
        ctx.out / EVENTS_FILE,
        ctx.out / STATS_FILE,
        ctx.out / REPORT_FILE,
        recorded_on=ctx.recorded_on,
        log=ctx.log,
    )


def _highlights(ctx: RunContext) -> None:
    run_highlights(
        ctx.out,
        ctx.camera,
        bucket_prefix=ctx.bucket_prefix,
        video=ctx.video if ctx.render else None,
        card_date=ctx.recorded_on,
        log=ctx.log,
    )


def _ball_from(ctx: RunContext) -> str:
    """The tracker that made ball.parquet. A file with no name beside it is from the time when
    there was only the rules tracker."""
    path = ctx.out / TRACKER_FILE
    return path.read_text().strip() if path.exists() else RULES


def _same_tracker(ctx: RunContext) -> bool:
    return _ball_from(ctx) == ctx.ball_tracker


def check_tracker(ctx: RunContext, only: Sequence[str] | None) -> None:
    """Say when `only` leaves out the ball stage and ball.parquet is from another tracker than
    the one this run asks for, and warn when the ball this run uses isn't the default tracker's,
    because `REAL_DETECTION_CONF` is set for that one."""
    keeps = only is not None and "ball" not in only and (ctx.out / BALL_FILE).exists()
    if keeps and not _same_tracker(ctx):
        ctx.log(
            f"ball.parquet is from the {_tracker_name(_ball_from(ctx))}, not the "
            f"{_tracker_name(ctx.ball_tracker)}. Add ball to --stages to track the ball again"
        )
    used = _ball_from(ctx) if keeps else ctx.ball_tracker
    if used != DEFAULT_TRACKER:
        ctx.log(
            f"WARNING: REAL_DETECTION_CONF is set for the {_tracker_name(DEFAULT_TRACKER)}, not "
            f"the {_tracker_name(used)}, so the rallies and events stages may count a wrong ball "
            "as sure. Don't use this run to tune rallies"
        )


def _events_from(ctx: RunContext) -> str | None:
    """The spotter that made candidates.parquet. None for the deleted rule spotter (#284), which
    left no name."""
    path = ctx.out / SPOTTER_FILE
    return path.read_text().strip() if path.exists() else None


def _same_spotter(ctx: RunContext) -> bool:
    return _events_from(ctx) == ctx.spotter


def _decoder_from(ctx: RunContext) -> str:
    """The decoder that made the events."""
    path = ctx.out / DECODER_FILE
    return path.read_text().strip() if path.exists() else UNNAMED_DECODER


def _rule_from(ctx: RunContext) -> str:
    """The rule that picked the winners in the events."""
    path = ctx.out / RULE_FILE
    return path.read_text().strip() if path.exists() else NO_RULE


def _walls_from(ctx: RunContext) -> str:
    """The rule that read ends at a wall in the events."""
    path = ctx.out / WALL_FILE
    return path.read_text().strip() if path.exists() else NO_WALLS


def _wall_name(ctx: RunContext) -> str:
    """The wall rule this run asks for, as `wall_rule.txt` names it."""
    return NO_WALLS if ctx.wall_rule is None else wall_rule_name(ctx.wall_rule)


def _same_events(ctx: RunContext) -> bool:
    same_decoder = _decoder_from(ctx) == DECODER
    same_rules = _rule_from(ctx) == str(WINNER_RULE) and _walls_from(ctx) == _wall_name(ctx)
    return _same_spotter(ctx) and same_decoder and same_rules


def check_kept_events(ctx: RunContext, only: Sequence[str] | None) -> None:
    """Say when `only` leaves out the events stage and the events are from another spotter than
    the one this run asks for, or from the deleted decoder, or have winners or ends at a wall from
    another rule."""
    keeps = only is not None and "events" not in only and (ctx.out / CANDIDATES_FILE).exists()
    if keeps and not _same_spotter(ctx):
        ctx.log(
            f"events.json is from the {_spotter_name(_events_from(ctx))}, not the "
            f"{_spotter_name(ctx.spotter)}. Add events to --stages to spot the events again"
        )
    if keeps and _decoder_from(ctx) != DECODER:
        ctx.log(
            f"events.json is from the {_decoder_from(ctx)} decoder, not the {DECODER} "
            "decoder. Add events to --stages to make the events again"
        )
    if keeps and _rule_from(ctx) != str(WINNER_RULE):
        ctx.log(
            f"the winners in events.json are from {_rule_from(ctx)}, not {WINNER_RULE}. "
            "Add events to --stages to pick the winners again"
        )
    if keeps and _walls_from(ctx) != _wall_name(ctx):
        ctx.log(
            f"the ends in events.json were read with {_walls_from(ctx)}, but this run asks for "
            f"{_wall_name(ctx)}. Add events to --stages to read the ends again"
        )


def _reels_done(ctx: RunContext) -> bool:
    """Every MP4 highlights.json names belongs to this run, not one it was copied from. With
    `render`, every reel has its MP4 in reels/."""
    reels = load(Highlights, ctx.out / HIGHLIGHTS_FILE).reels
    paths = [None if r.mp4 is None else r.mp4.path for r in reels]
    if any(p is not None and not p.startswith(f"{ctx.bucket_prefix}/") for p in paths):
        return False
    return not ctx.render or all(
        p is not None and (ctx.out / REELS / Path(p).name).exists() for p in paths
    )


STAGES: list[Stage[RunContext]] = [
    Stage("players", "Marti", (PLAYERS_FILE,), _players, uses_gpu=True),
    Stage("background", "Robby", (BACKGROUNDS,), _background),
    Stage("ball", "Robby", (BALL_FILE,), _ball, complete=_same_tracker, uses_gpu=True),
    Stage("rallies", "Marti", (RALLIES_FILE, EVENTS_FILE), _rallies),
    Stage("events", "Robby", (CANDIDATES_FILE, EVENTS_FILE), _events, complete=_same_events),
    Stage("stats", "Robby", (STATS_FILE,), _stats),
    Stage("report", "Robby", (REPORT_FILE,), _report),
    Stage("highlights", "Marti", (HIGHLIGHTS_FILE,), _highlights, complete=_reels_done),
]


def check_camera(ctx: RunContext) -> str | None:
    """Log whether the calibration's court lines sit on this video's paint (docs/COURT.md).

    Returns the message when the camera seems to have moved or the check can't tell, so the run
    can repeat it at the end. It never stops a run: a person decides what the video needs.
    """
    name = f"{ctx.camera.camera_id} v{ctx.camera.version}"
    try:
        picture = median_picture(ctx.video, ctx.frames, sample_frames(ctx.frames.num_rows))
    except Exception as error:  # a stage that needs the video raises
        problem = f"{type(error).__name__}: {error}"
        ctx.log(f"camera check: can't check {name}, can't read the video: {problem}")
        return None
    height, width = picture.shape[:2]
    size = ctx.camera.image_size
    if (width, height) != (size.width, size.height):
        ctx.log(
            f"camera check: can't check {name}, the video is "
            f"{width}x{height} and the calibration {size.width}x{size.height}"
        )
        return None
    try:
        check = check_lines(ctx.camera, picture)
    except Exception as error:  # the check only reports, so a fault in it must not stop a run
        ctx.log(f"camera check: can't check {name}: {type(error).__name__}: {error}")
        return None
    message = check.message(ctx.camera)
    ctx.log(message)
    return None if check.verdict == "ok" else message


class RunInputError(ValueError):
    """An input `dink run` needs is missing or doesn't fit."""


def default_run_id(today: date | None = None) -> str:
    """`{YYYYMMDD}-{short commit}`, or `{YYYYMMDD}-local` outside a git checkout."""
    day = (today or datetime.now(UTC).date()).strftime("%Y%m%d")
    commit = git_commit().removesuffix("-dirty")
    return f"{day}-{'local' if commit == 'unknown' else commit}"


def catalog_row(folder: Path, video_id: str) -> CatalogRow | None:
    """The video's row in the local bucket folder's catalog, or None without one."""
    path = folder / "catalog" / "catalog.parquet"
    if not path.exists():
        return None
    return next((r for r in CATALOG.rows(CATALOG.read(path)) if r.video_id == video_id), None)


def _probe_fps(video: Path) -> float:
    import av

    with av.open(str(video)) as container:
        rate = container.streams.video[0].average_rate
    if not rate:
        raise RunInputError(f"{video.name} has no frame rate, so pass a catalog with its row")
    return float(rate)


def _calibration(
    folder: Path, video_id: str, camera_id: str | None, row: CatalogRow | None
) -> CameraCalibration:
    """The latest calibration of `camera_id`, or else of the video's catalog camera."""
    if camera_id is None and row is None:
        raise RunInputError(
            f"{video_id} isn't in {folder}/catalog/catalog.parquet, so pass --camera"
        )
    store = FolderStore(folder)
    try:
        if camera_id is None:
            camera = camera_for_video(store, video_id)
        else:
            camera = latest_calibration(store, camera_id)
    except (CalibrationFileError, CatalogError) as error:
        raise RunInputError(f"{folder}/{error}") from None
    if camera is None:
        missing = camera_id or (row.camera_id if row else None)
        raise RunInputError(
            f"{missing} has no calibration in {folder}/cameras. Calibrate the camera with dink "
            "calibrate if it's new, then copy the calibrations from R2 as docs/DATA.md says"
        )
    return camera


def _ball_model(folder: Path, tracker: str) -> Path:
    """Where the trained tracker's file is in the local bucket folder."""
    if not re.fullmatch(VERSION, tracker):
        raise RunInputError(
            f"the ball tracker must be a trained version such as v1, not {tracker!r}"
        )
    return folder / MODELS / tracker / MODEL_FILE


def _spotter_model(folder: Path, spotter: str) -> Path:
    """Where the trained spotter's file is in the local bucket folder."""
    if not re.fullmatch(spotters.VERSION, spotter):
        raise RunInputError(f"the spotter must be a trained version such as v1, not {spotter!r}")
    return folder / spotters.MODELS / spotter / spotters.MODEL_FILE


def check_model(ctx: RunContext, will_run: Sequence[str]) -> None:
    """Stop when the ball stage or the events stage is one of those that `will_run` and its model
    is missing, or can't be used here."""
    if "ball" in will_run and not ctx.ball_model.exists():
        raise RunInputError(
            f"{ctx.ball_model} is missing. Copy it from R2 with\n"
            f"  uv run --env-file .env rclone copy r2:dinkdata/{MODELS}/{ctx.ball_tracker} "
            f"{shlex.quote(str(ctx.ball_model.parent))}"
        )
    if "events" in will_run:
        try:
            spotters.check_spotter(ctx.spotter_model)
        except spotters.MissingSpotterError as error:
            raise RunInputError(
                f"{error}. Copy it from R2 with\n"
                f"  uv run --env-file .env rclone copy r2:dinkdata/{spotters.MODELS}/{ctx.spotter} "
                f"{shlex.quote(str(ctx.spotter_model.parent))}"
            ) from None
        except spotters.SpotterModelError as error:
            raise RunInputError(str(error)) from None


def check_rallies(ctx: RunContext, will_run: Sequence[str]) -> None:
    """Stop when the events stage will run on a run from before rallies_stage.json was kept, and
    the rallies stage won't write it first."""
    if "events" in will_run and "rallies" not in will_run:
        copy = ctx.out / RALLIES_FILE
        if not copy.exists():
            raise RunInputError(
                f"{copy} is missing, because this run is from before the rallies stage kept it. "
                "Make the rallies again with --stages rallies,events,stats,report,highlights, and "
                "repeat the options the run was made with, such as --rally-end"
            )


def run_info(ctx: RunContext) -> RunInfo:
    """What run.json says about this command's run."""
    return RunInfo(
        run_id=ctx.run_id,
        video_id=ctx.video_id,
        device=ctx.device,
        code_commit=git_commit(),
        image_tag=os.environ.get(IMAGE_TAG_VARIABLE) or None,
    )


def open_run(
    video_id: str,
    run_id: str,
    *,
    folder: Path,
    videos: Path,
    camera_id: str | None,
    render: bool,
    use_ball: bool,
    log: Log,
    ball_tracker: str = DEFAULT_TRACKER,
    spotter: str = DEFAULT_SPOTTER,
    wall_rule: WallRule | None = None,
) -> RunContext:
    """Find and validate a run's inputs: the video and its frames.parquet in `videos`, its
    camera from the catalog in `folder` or `camera_id`, and that camera's latest calibration
    in `folder`. `ball_tracker` and `spotter` are trained versions. `check_model` looks for
    their models."""
    try:
        TypeAdapter(RunId).validate_python(run_id)
    except ValidationError:
        raise RunInputError(
            f"run id {run_id!r} must be letters, digits, '.', '_' or '-', up to 64"
        ) from None
    video = videos / f"{video_id}.mp4"
    frames_path = videos / f"{video_id}.frames.parquet"
    for path in (video, frames_path):
        if not path.exists():
            raise RunInputError(f"{path} is missing. Copy it from R2 as docs/DATA.md says")
    model = _ball_model(folder, ball_tracker)
    spotter_model = _spotter_model(folder, spotter)
    row = catalog_row(folder, video_id)
    camera = _calibration(folder, video_id, camera_id, row)
    recorded = row.uploaded_at.date() if row and row.uploaded_at else None
    return RunContext(
        run_id=run_id,
        video_id=video_id,
        out=folder / "runs" / run_id / video_id,
        video=video,
        frames=FRAMES.read(frames_path),
        camera=camera,
        fps_nominal=row.fps_nominal if row else _probe_fps(video),
        recorded_on=recorded,
        render=render,
        use_ball=use_ball,
        device=pick_device(),
        log=log,
        ball_tracker=ball_tracker,
        ball_model=model,
        spotter=spotter,
        spotter_model=spotter_model,
        wall_rule=wall_rule,
    )
