"""The `dink` command-line tool.

Each subcommand is built in its own ticket (docs/DESIGN.md section 14). Until then it prints
"not built yet" and exits with code 1, so scripts never mistake a placeholder for real work.
"""

import os
import shlex
from enum import StrEnum
from importlib.metadata import version as _pkg_version
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, cast

import typer

from dinkdata.ball import DEFAULT_TRACKER
from dinkdata.events import DEFAULT_SPOTTER
from dinkdata.run.commit import git_commit

if TYPE_CHECKING:
    from dinkdata.contracts.common import Split
    from dinkdata.data.r2 import ListingStore

app = typer.Typer(
    name="dink",
    help="DinkData: turn PickleCam recordings into per-player stats and highlight reels.",
    no_args_is_help=True,
)

PLACEHOLDERS = {
    "catalog": "Sync the list of PickleCam videos into the catalog.",
    "sample": "Pick the sample and gold games, holding out whole facilities.",
    "fetch": "Copy selected videos and their frame timestamps into storage.",
    "report": "Build the one-page report for a game.",
}


def _placeholder(name: str, summary: str) -> None:
    def command() -> None:
        typer.echo(f"`dink {name}` is not built yet. See docs/DESIGN.md section 14.", err=True)
        raise typer.Exit(code=1)

    command.__doc__ = summary
    app.command(name=name)(command)


for _name, _summary in PLACEHOLDERS.items():
    _placeholder(_name, _summary)


contracts_app = typer.Typer(help="File formats: JSON Schemas generated from the pydantic models.")
app.add_typer(contracts_app, name="contracts")


@contracts_app.command("export")
def contracts_export(
    out: Annotated[Path, typer.Option(help="Folder for the *.schema.json files.")] = Path(
        "contracts"
    ),
    check: Annotated[bool, typer.Option(help="Only check that the schemas are current.")] = False,
) -> None:
    """Write contracts/*.schema.json from the models, or check that they are current."""
    from dinkdata.contracts.export import stale_schemas, write_schemas

    if check:
        stale = stale_schemas(out)
        if stale:
            typer.echo(f"Stale schemas: {', '.join(stale)}. Run `dink contracts export`.", err=True)
            raise typer.Exit(code=1)
        typer.echo("Schemas are current.")
        return
    for path in write_schemas(out):
        typer.echo(f"Wrote {path}")


class IdKind(StrEnum):
    video = "video"
    camera = "camera"
    facility = "facility"


@contracts_app.command("upgrade-rallies")
def contracts_upgrade_rallies(
    labels: Annotated[Path, typer.Option(help="Local folder for label files.")] = Path("labels"),
) -> None:
    """Save each labeller's latest v1 rallies.json as a new v3 version. Nothing is overwritten."""
    import json

    from dinkdata.contracts.common import to_json
    from dinkdata.contracts.rallies import upgrade_v1
    from dinkdata.studio import store

    upgraded = 0
    for folder in sorted((labels / store.GOLD_RALLIES).glob("*/*")):
        path = store.latest(folder, ".json")
        if path is None or json.loads(path.read_text()).get("schema") != "dinkdata.rallies/v1":
            continue
        new = store.write_new_version(
            folder, to_json(upgrade_v1(json.loads(path.read_text()))).encode(), ".json"
        )
        typer.echo(f"Upgraded {path} to {new.name}. Re-check its winners in the labeller.")
        upgraded += 1
    typer.echo(f"Upgraded {upgraded} file(s).")


@app.command(name="id")
def make_id(kind: IdKind) -> None:
    """Print the opaque id for a PickleCam id. Run with `uv run --env-file .env dink id video`.

    It asks for the PickleCam id at a hidden prompt, so the id stays out of shell history.
    """
    from dinkdata.contracts import ids

    try:
        key = ids.key_from_env(os.environ)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    raw = typer.prompt(f"PickleCam {kind.value} id", hide_input=True)
    make = {"video": ids.video_id, "camera": ids.camera_id, "facility": ids.facility_id}
    try:
        typer.echo(make[kind.value](raw, key))
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None


class SplitChoice(StrEnum):
    train = "train"
    dev = "dev"
    test = "test"


@app.command()
def ingest(
    video: Annotated[
        Path, typer.Argument(help="The downloaded MP4. Rename it first if its name has an id.")
    ],
    split: Annotated[
        SplitChoice | None,
        typer.Option(help="Split for a game from a new facility.", show_default=False),
    ] = None,
    videos: Annotated[
        Path, typer.Option(help="Local folder for the prepared video, as the studio reads it.")
    ] = Path("data/videos"),
) -> None:
    """Prepare one hand-downloaded game and upload it to R2.

    Run with `uv run --env-file .env dink ingest game.mp4`. It asks for the session id,
    facility and court at a hidden prompt, so they stay out of shell history and output.
    """
    from dinkdata.contracts import ids
    from dinkdata.contracts.common import Split
    from dinkdata.data import ingest as intake
    from dinkdata.data import r2
    from dinkdata.video import ffmpeg

    missing = intake.missing_tools()
    if missing:
        typer.echo(
            f"Missing {', '.join(missing)}. Install ffmpeg with `brew install ffmpeg` and "
            "rclone with scripts/r2-setup.sh.",
            err=True,
        )
        raise typer.Exit(code=1)
    try:
        key = ids.key_from_env(os.environ)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    if not video.is_file():
        typer.echo("That video file doesn't exist.", err=True)
        raise typer.Exit(code=1)
    session_id = typer.prompt("PickleCam session id", hide_input=True, confirmation_prompt=True)
    facility = typer.prompt("Facility, as the dashboard names it", hide_input=True)
    court = typer.prompt("Court number", hide_input=True)
    secrets = [session_id, facility, str(video), video.name]
    try:
        game = intake.Game(session_id, facility, intake.parse_court(court))
        typer.echo("Checking every frame. A 15-minute game takes about 2 minutes.")
        report = intake.ingest(
            video, game, key, r2.RcloneStore(), videos, cast(Split, split.value) if split else None
        )
    except (ValueError, ffmpeg.FfmpegError, r2.RcloneError) as error:
        typer.echo(intake.redact(str(error), secrets), err=True)
        raise typer.Exit(code=1) from None

    where = "New facility" if report.new_facility else "Known facility"
    typer.echo(f"{where} {report.facility_id}, {report.split} split. Camera {report.camera_id}.")
    if report.already_ingested:
        typer.echo(f"{report.video_id} is already in R2 and the catalog. Nothing to do.")
        return
    typer.echo(f"{report.frames} frames, {report.dropped} dropped, {report.duplicates} duplicated.")
    for path in report.uploaded:
        typer.echo(f"Uploaded {path}")
    typer.echo(report.video_id)


@app.command("assign-camera")
def assign_camera(
    video_id: Annotated[str, typer.Argument(help="The game to change, such as v_ and 16 hex.")],
    camera_id: Annotated[
        str, typer.Argument(help="The camera that filmed it, already in the catalog.")
    ],
) -> None:
    """Give one game the id of another camera at its facility, in the catalog in R2.

    Use it when the game's picture shows another camera's view. Run with
    `uv run --env-file .env dink assign-camera <video_id> <camera_id>`. The game takes that
    camera's setup too, and no other row changes.
    """
    from dinkdata.data import ingest as intake
    from dinkdata.data import r2

    try:
        before, after = intake.assign_camera(r2.RcloneStore(), video_id, camera_id)
    except (ValueError, r2.RcloneError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    if before == after:
        typer.echo(f"{video_id} already has camera {camera_id}. Nothing to do.")
        return
    typer.echo(f"{video_id}: camera {before.camera_id} is now {after.camera_id}.")
    old, new = before.setup or "not calibrated", after.setup or "not calibrated"
    typer.echo(f"Setup {old} is now {new}. The split is still {after.split}.")


@app.command()
def studio(
    rallies: Annotated[
        str | None,
        typer.Option(
            help="Video id to label in rally mode, from `dink id video`.", show_default=False
        ),
    ] = None,
    label: Annotated[
        str | None,
        typer.Option(
            help="Video id to label in events mode, on top of its rally gold.", show_default=False
        ),
    ] = None,
    feet: Annotated[
        str | None,
        typer.Option(
            help="Video id to label in foot mode: foot clicks on serve frames from its rally gold.",
            show_default=False,
        ),
    ] = None,
    named_feet: Annotated[
        str | None,
        typer.Option(
            help="Video id to label in named foot mode: named foot clicks on frames spread "
            "through its rally gold, the gold for the reel marker.",
            show_default=False,
        ),
    ] = None,
    labeller: Annotated[str | None, typer.Option(help="Your short handle, such as marti.")] = None,
    rallies_from: Annotated[
        str | None,
        typer.Option(
            help="Events and both foot modes: whose rally gold to build on. Defaults to yours.",
            show_default=False,
        ),
    ] = None,
    silver: Annotated[
        bool,
        typer.Option(
            "--silver",
            help="Events mode: review Claude's draft of a train game instead of building on "
            "rally gold. Saves silver labels, which need no winner.",
        ),
    ] = False,
    split: Annotated[
        SplitChoice | None,
        typer.Option(
            help="Both foot modes and --silver: the video's split. Read from the catalog when R2 "
            "is on.",
            show_default=False,
        ),
    ] = None,
    frames: Annotated[
        int,
        typer.Option(help="Both foot modes: frames to click on the video.", min=1),
    ] = 25,
    videos: Annotated[
        Path, typer.Option(help="Local folder of videos named <video_id>.mp4, as in R2.")
    ] = Path("data/videos"),
    labels: Annotated[Path, typer.Option(help="Local folder for label files.")] = Path("labels"),
    local: Annotated[
        bool, typer.Option("--local", help="Keep labels on this machine and skip R2.")
    ] = False,
    port: Annotated[int, typer.Option(help="Port on 127.0.0.1.")] = 8765,
) -> None:
    """Open the labelling studio in rally mode (--rallies), events mode (--label), foot mode
    (--feet) or named foot mode (--named-feet).

    Videos are found by id, so a file name with a session id never reaches the command line.
    Run with `uv run --env-file .env` so saves also go to R2. Events and both foot modes
    download the video and its frames.parquet from R2 when they aren't in --videos.
    """
    chosen = [v for v in (rallies, label, feet, named_feet) if v is not None]
    if labeller is None or len(chosen) != 1:
        typer.echo(
            "Pick one mode: dink studio --rallies <video_id> --labeller <handle> for rally mode, "
            "dink studio --label <video_id> --labeller <handle> for events mode, "
            "dink studio --feet <video_id> --labeller <handle> for foot mode, or "
            "dink studio --named-feet <video_id> --labeller <handle> for named foot mode.",
            err=True,
        )
        raise typer.Exit(code=1)
    if silver and label is None:
        typer.echo("--silver goes with --label: silver is reviewed in events mode.", err=True)
        raise typer.Exit(code=1)
    video_id = chosen[0]
    try:
        import uvicorn

        from dinkdata.studio import sync
        from dinkdata.studio.server import create_app
    except ImportError:
        typer.echo(
            "The studio needs its extras: uv sync --extra cv --extra cpu --extra studio", err=True
        )
        raise typer.Exit(code=1) from None
    from dinkdata.data import r2

    store = None
    if not local and not r2.rclone_missing() and os.environ.get("RCLONE_CONFIG_R2_TYPE"):
        store = sync.RcloneLabelStore()
    elif not local:
        typer.echo("R2 is off, so labels stay in --labels. Run with uv run --env-file .env.")
    try:
        foot_video = feet or named_feet
        video_split = _studio_split(store, video_id, split) if foot_video or silver else None
        if foot_video:
            video, frame_table = sync.fetch_video(store, videos, foot_video)
            studio_app = create_app(
                video,
                foot_video,
                labeller,
                labels,
                mode="named_feet" if named_feet else "feet",
                frames=frame_table,
                store=store,
                rallies_from=rallies_from,
                split=video_split,
                count=frames,
            )
        elif label:
            if silver:
                from dinkdata.studio.silver import require_train

                require_train(label, video_split)  # before it downloads the video
            video, frame_table = sync.fetch_video(store, videos, label)
            studio_app = create_app(
                video,
                label,
                labeller,
                labels,
                mode="events",
                frames=frame_table,
                store=store,
                rallies_from=rallies_from,
                split=video_split,
                silver=silver,
            )
        else:
            studio_app = create_app(
                videos / f"{video_id}.mp4", video_id, labeller, labels, store=store
            )
    except (ValueError, r2.RcloneError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    mode = "Named foot" if named_feet else "Foot" if feet else "Events" if label else "Rally"
    typer.echo(f"{mode} mode for {video_id}: http://127.0.0.1:{port}")
    uvicorn.run(studio_app, host="127.0.0.1", port=port)


def _studio_split(
    store: "ListingStore | None", video_id: str, given: SplitChoice | None
) -> "Split":
    """The video's split, from the catalog in R2, or from --split when R2 is off."""
    import tempfile

    from dinkdata.eval.load import read_catalog
    from dinkdata.studio.feet import resolve_split

    if store is None:
        catalog = None
    else:
        with tempfile.TemporaryDirectory() as work:
            catalog = read_catalog(store, Path(work))
    return resolve_split(catalog, video_id, cast("Split", given.value) if given else None)


@app.command("silver-changes")
def silver_changes(
    video_id: Annotated[str, typer.Argument(help="The train game, reviewed with --silver.")],
    labeller: Annotated[str, typer.Option(help="Whose reviewed file, such as robby.")],
    draft_version: Annotated[
        int | None,
        typer.Option(
            help="The draft that has every rally as it was when it was reviewed, when Claude "
            "made more than one. Defaults to the latest.",
            show_default=False,
            min=1,
        ),
    ] = None,
    labels: Annotated[Path, typer.Option(help="Local folder for label files.")] = Path("labels"),
) -> None:
    """Count the marks a review changed, added and removed in Claude's silver draft, by kind.

    Compares the latest reviewed file with the latest draft, both from --labels, and prints a
    markdown table for the game's ticket. It stops when Claude's drafts differ on a reviewed
    rally, unless --draft-version names the draft.
    """
    from dinkdata.studio import silver

    try:
        draft, compared = silver.load_draft(labels, video_id, draft_version)
        reviewed, version = silver.load_reviewed(labels, video_id, labeller)
        if draft_version is None:
            every = silver.load_every_draft(labels, video_id)
            silver.same_in_every_draft(draft, reviewed, every)
        changes = silver.compare(draft, reviewed)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    title = f"{video_id}: {labeller} v{version} against Claude's draft v{compared}"
    typer.echo(silver.render(changes, title))


LOCAL_CAMERAS = Path("data/cameras-local")
"""Where `dink calibrate --local` saves: a scratch folder that dink run never reads."""
R2_CAMERAS = Path("data/r2/cameras")
"""The calibrations dink run and dink eval read, copied from R2."""


@app.command()
def calibrate(
    camera_id: Annotated[str, typer.Argument(help="Camera id, such as c_ and 16 hex.")],
    labeller: Annotated[str | None, typer.Option(help="Your short handle, such as robby.")] = None,
    video: Annotated[
        str | None,
        typer.Option(
            help="Video id to calibrate on. Defaults to the camera's first video in the catalog.",
            show_default=False,
        ),
    ] = None,
    videos: Annotated[
        Path, typer.Option(help="Local folder of videos named <video_id>.mp4, as in R2.")
    ] = Path("data/videos"),
    cameras: Annotated[
        Path | None,
        typer.Option(
            help="Local folder of calibrations. Defaults to data/cameras, or "
            "data/cameras-local with --local.",
            show_default=False,
        ),
    ] = None,
    local: Annotated[
        bool,
        typer.Option(
            "--local",
            help="Skip R2 and save to a scratch folder, never one that copies R2.",
        ),
    ] = False,
    from_version: Annotated[
        str | None,
        typer.Option(
            "--from",
            help="Reopen a saved version, such as v2, to edit it. Saving makes the next version.",
            show_default=False,
        ),
    ] = None,
    port: Annotated[int, typer.Option(help="Port on 127.0.0.1.")] = 8765,
) -> None:
    """Calibrate a camera from clicked court points, in the studio's Calibrate mode.

    The page shows the median of about 25 frames of one of the camera's videos. Saving writes
    camera.json and clicks.json as the camera's next version in R2 and in --cameras. A new
    calibration starts with the latest version's overlay rectangles. --from v<n> starts with
    all of version n's clicks, rectangles and setup, on its video unless --video names another,
    and still saves a new version. Run with
    `uv run --env-file .env` so the catalog, the video and the saves use R2. A --local save
    never reaches R2, so its version numbers can clash with R2's, and it goes to
    data/cameras-local instead.
    """
    if labeller is None:
        typer.echo(
            "Say who is calibrating: dink calibrate <camera_id> --labeller <handle>.", err=True
        )
        raise typer.Exit(code=1)
    try:
        import uvicorn

        from dinkdata.studio import calibrate as calibrate_mode
        from dinkdata.studio import sync
        from dinkdata.studio.server import create_calibrate_app
    except ImportError:
        typer.echo(
            "Calibrate mode needs its extras: uv sync --extra cv --extra cpu --extra studio",
            err=True,
        )
        raise typer.Exit(code=1) from None
    import tempfile

    from dinkdata.contracts.catalog import CATALOG
    from dinkdata.court.floor import CAMERAS
    from dinkdata.data import r2
    from dinkdata.data.ingest import CATALOG_PATH

    if local:
        cameras = cameras or LOCAL_CAMERAS
        if cameras.resolve() in (CAMERAS.resolve(), R2_CAMERAS.resolve()):
            typer.echo(
                f"--local saves never reach R2, so they can't go to {cameras}, which holds "
                f"R2's calibrations. Leave out --cameras to save to {LOCAL_CAMERAS}.",
                err=True,
            )
            raise typer.Exit(code=1)
    cameras = cameras or CAMERAS

    store = None
    if not local:
        if r2.rclone_missing() or not os.environ.get("RCLONE_CONFIG_R2_TYPE"):
            typer.echo(
                "R2 is off, so a save can't take a version number. Run with "
                "uv run --env-file .env, or pass --local for a scratch save to "
                f"{LOCAL_CAMERAS}.",
                err=True,
            )
            raise typer.Exit(code=1)
        store = sync.RcloneLabelStore()

    reopen = None
    if from_version is not None:
        reopen = calibrate_mode.parse_version(from_version)
        if isinstance(reopen, calibrate_mode.Refusal):
            typer.echo(reopen.message, err=True)
            raise typer.Exit(code=1)
    start = calibrate_mode.starting_point(
        camera_id, cameras=cameras, store=store, from_version=reopen
    )
    if isinstance(start, calibrate_mode.Refusal):
        typer.echo(start.message, err=True)
        raise typer.Exit(code=1)
    if start.from_version is not None:
        video = video or start.video_id
        typer.echo(f"Editing v{start.from_version} of {camera_id}. Saving makes a new version.")
    elif start.rects_from is not None:
        typer.echo(f"Starting with the overlay rectangles of v{start.rects_from}.")
    try:
        if store is None:
            if video is None:
                typer.echo(
                    "--local skips R2, so the catalog can't pick the camera's video. Pass "
                    "--video <video_id>.",
                    err=True,
                )
                raise typer.Exit(code=1)
            typer.echo(f"R2 is off: the catalog isn't checked and saves go to {cameras}.")
            video_id = video
        else:
            with tempfile.TemporaryDirectory() as work:
                local_catalog = Path(work) / "catalog.parquet"
                store.get(CATALOG_PATH, local_catalog)
                rows = CATALOG.rows(CATALOG.read(local_catalog))
            video_id = calibrate_mode.pick_video(rows, camera_id, video)
        mp4, frames = sync.fetch_video(store, videos, video_id)
        typer.echo(f"Making the median picture of {video_id}...")
        calibrate_app = create_calibrate_app(
            mp4, frames, camera_id, video_id, labeller, cameras, store=store, start=start
        )
    except (ValueError, r2.RcloneError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"Calibrate mode for {camera_id} on {video_id}: http://127.0.0.1:{port}")
    uvicorn.run(calibrate_app, host="127.0.0.1", port=port)


@app.command(name="run")
def run_pipeline(
    video_id: Annotated[str, typer.Argument(help="The recording, such as v_0123456789abcdef.")],
    run_id: Annotated[
        str | None,
        typer.Option(
            help="Names runs/{run_id}/. Defaults to today's date and the commit, with -serve "
            "for --rally-end serve, so the two rules land in separate runs."
        ),
    ] = None,
    stages: Annotated[
        str | None,
        typer.Option(help="Only these stages, comma-separated, such as rallies,highlights."),
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Run stages again even when their files exist.")
    ] = False,
    camera: Annotated[
        str | None, typer.Option(help="The camera id, when the catalog doesn't have the video.")
    ] = None,
    folder: Annotated[
        Path, typer.Option(help="The local folder laid out like the R2 bucket. Runs go here.")
    ] = Path("data/r2"),
    videos: Annotated[
        Path, typer.Option(help="Folder with {video_id}.mp4 and {video_id}.frames.parquet.")
    ] = Path("data/videos"),
    render: Annotated[
        bool, typer.Option("--render/--no-render", help="Render a reel MP4 for every player.")
    ] = True,
    rally_end: Annotated[
        str,
        typer.Option(
            help="ball: end rallies at the ball when ball.parquet exists. serve: "
            "always at the next serve formation."
        ),
    ] = "ball",
    ball_tracker: Annotated[
        str,
        typer.Option(
            help="The version of the ball tracker, such as v1, read from models/ball/ in --folder."
        ),
    ] = DEFAULT_TRACKER,
    spotter: Annotated[
        str,
        typer.Option(
            help="The version of the event spotter, such as v1, read from models/spotter/ in "
            "--folder."
        ),
    ] = DEFAULT_SPOTTER,
    wall_rule: Annotated[
        bool,
        typer.Option(
            "--wall-rule/--no-wall-rule",
            help="Read a rally's end from the ball's flight when its last touch has no place on "
            "the floor, such as a wall. Off until both owners have seen the dev read of #355.",
        ),
    ] = False,
) -> None:
    """Run the pipeline on one recording into runs/{run_id}/{video_id}/ (DESIGN 5).

    It reads only local files, never R2, and the calibration comes from cameras/ in --folder.
    run.json records each stage's status, device and seconds. Stages whose files exist are
    skipped, so a stopped run resumes. Stages not built yet are skipped with a note. Before the
    first stage that runs, it checks that the camera's calibration fits this video, and reports a
    camera that may have moved.
    """
    from dinkdata.events.flight import WallRule
    from dinkdata.run.pipeline import StageError, run_stages
    from dinkdata.run.stages import (
        STAGES,
        RunInputError,
        check_camera,
        check_kept_events,
        check_model,
        check_rallies,
        check_tracker,
        default_run_id,
        open_run,
        run_info,
    )

    if rally_end not in ("ball", "serve"):
        typer.echo("--rally-end must be ball or serve.", err=True)
        raise typer.Exit(code=1)
    run_id = run_id or default_run_id() + ("-serve" if rally_end == "serve" else "")
    flags: list[str] = []
    try:
        ctx = open_run(
            video_id,
            run_id,
            folder=folder,
            videos=videos,
            camera_id=camera,
            render=render,
            use_ball=rally_end == "ball",
            log=typer.echo,
            ball_tracker=ball_tracker,
            spotter=spotter,
            wall_rule=WallRule() if wall_rule else None,
        )
        only = [s.strip() for s in stages.split(",") if s.strip()] if stages else None
        check_tracker(ctx, only)
        check_kept_events(ctx, only)

        def check(will_run: list[str]) -> None:
            check_model(ctx, will_run)
            check_rallies(ctx, will_run)
            if flag := check_camera(ctx):
                flags.append(flag)

        run_stages(
            STAGES,
            ctx,
            out=ctx.out,
            info=run_info(ctx),
            only=only,
            force=force,
            log=typer.echo,
            before_first=check,
        )
    except (RunInputError, StageError, ValueError) as error:
        typer.echo(str(error), err=True)
        for flag in flags:
            typer.echo(flag)
        raise typer.Exit(code=1) from None
    typer.echo(f"Run {run_id} is in {ctx.out}")
    for flag in flags:
        typer.echo(flag)


eval_app = typer.Typer()
app.add_typer(eval_app, name="eval")


@eval_app.callback(invoke_without_command=True)
def eval_run(
    ctx: typer.Context,
    run: Annotated[
        str | None,
        typer.Option(help="The run to score, as in runs/{run_id}/.", show_default=False),
    ] = None,
    split: Annotated[
        SplitChoice | None,
        typer.Option(
            help="dev or test. train is refused. Optional with --against, when both runs were "
            "scored on one shared split.",
            show_default=False,
        ),
    ] = None,
    against: Annotated[
        str | None,
        typer.Option(
            help="Compare --run with this older run, from their saved evals. Scores nothing.",
            show_default=False,
        ),
    ] = None,
    r2: Annotated[
        bool, typer.Option("--r2", help="Read and write the R2 bucket instead of --folder.")
    ] = False,
    folder: Annotated[
        Path, typer.Option(help="A local folder laid out like the R2 bucket.")
    ] = Path("data/r2"),
    gold_labeller: Annotated[
        list[str] | None,
        typer.Option(
            help="Whose gold counts when a video has two labellers, as KIND=HANDLE, such as "
            "gold-events=marti, or a bare handle for every kind. Repeat it for more kinds. "
            "Without it, each kind's gold owner counts (docs/EVAL.md).",
            show_default=False,
        ),
    ] = None,
) -> None:
    """Score a pipeline run against the gold set (docs/EVAL.md).

    Prints the markdown table for the PR and appends the rows to eval/{run_id}.csv. With
    --against, prints the before and after table of two scored runs and writes nothing.
    """
    from dinkdata.data import r2 as remote
    from dinkdata.eval.against import against_report
    from dinkdata.eval.load import load_eval_set, parse_gold_labellers
    from dinkdata.eval.report import render_table, write_csv
    from dinkdata.eval.score import METRICS, notes, score

    if ctx.invoked_subcommand is not None:
        given = [run, split, against, gold_labeller, r2 or None, folder != Path("data/r2") or None]
        if any(v is not None for v in given):
            typer.echo(
                f"Put the options after `{ctx.invoked_subcommand}`: `dink eval` doesn't take "
                "its own options with a subcommand.",
                err=True,
            )
            raise typer.Exit(code=1)
        return
    if run is None:
        typer.echo("Pass --run <run_id> to score a run.", err=True)
        raise typer.Exit(code=1)
    if against is None and split is None:
        typer.echo("Pass --split dev or --split test to score a run.", err=True)
        raise typer.Exit(code=1)
    if against is not None and gold_labeller is not None:
        typer.echo("--against reads saved evals, so it can't take --gold-labeller.", err=True)
        raise typer.Exit(code=1)

    store = _eval_store(r2, folder)
    try:
        if against is not None:
            typer.echo(against_report(store, run, against, split, METRICS), nl=False)
            return
        assert split is not None
        labellers = parse_gold_labellers(gold_labeller or [])
        eval_set = load_eval_set(store, run, split.value, labellers, eval_commit=git_commit())
        rows = score(eval_set)
        typer.echo(render_table(rows, notes(eval_set)))
        path = write_csv(store, rows)
    except (ValueError, remote.RcloneError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    _appended(len(rows), path, r2, folder)


@eval_app.command(name="agreement")
def eval_agreement(
    video_id: Annotated[str, typer.Argument(help="The video both labellers labelled.")],
    labellers: Annotated[
        tuple[str, str],
        typer.Option(
            help="Two handles: whose gold counts as gold, then whose stands in for the run.",
            show_default=False,
        ),
    ],
    r2: Annotated[
        bool, typer.Option("--r2", help="Read and write the R2 bucket instead of --folder.")
    ] = False,
    folder: Annotated[
        Path, typer.Option(help="A local folder laid out like the R2 bucket.")
    ] = Path("data/r2"),
) -> None:
    """Score one labeller's gold against another's, for the events gate (docs/EVAL.md).

    Prints the table and appends the rows to eval/agreement/{video_id}.csv.
    """
    from dinkdata.data import r2 as remote
    from dinkdata.eval.agreement import (
        agreement_notes,
        csv_path,
        load_agreement_set,
        score_agreement,
        title,
    )
    from dinkdata.eval.report import render_table, write_csv

    store = _eval_store(r2, folder)
    try:
        eval_set = load_agreement_set(store, video_id, labellers, eval_commit=git_commit())
        rows = score_agreement(eval_set)
        typer.echo(render_table(rows, agreement_notes(eval_set), title(eval_set)))
        path = write_csv(store, rows, path=csv_path(video_id))
    except (ValueError, remote.RcloneError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    _appended(len(rows), path, r2, folder)


def _eval_store(r2: bool, folder: Path) -> "ListingStore":
    """The R2 bucket, or the local folder laid out like it. Exits when the folder is missing."""
    from dinkdata.data import r2 as remote
    from dinkdata.data.folder import FolderStore

    if r2:
        return remote.RcloneStore()
    if folder.is_dir():
        return FolderStore(folder)
    typer.echo(f"{folder} doesn't exist. Pass --folder, or --r2 to read the bucket.", err=True)
    raise typer.Exit(code=1)


def _appended(count: int, path: str, r2: bool, folder: Path) -> None:
    if r2:
        typer.echo(f"Appended {count} rows to {path} in R2.")
    else:
        typer.echo(f"Appended {count} rows to {folder / path} on this machine. It isn't in R2.")


@app.command()
def stats(
    events: Annotated[Path, typer.Option(help="The game log, events.json.")],
    run_id: Annotated[str, typer.Option(help="The pipeline run the game log came from.")],
    out: Annotated[Path, typer.Option(help="Where to write stats.json.")] = Path("stats.json"),
) -> None:
    """Compute every v1 stat for every player from events.json (docs/STATS.md).

    It knows neither the camera's framing nor where the teams stand, so it doesn't leave out serve
    stats by framing and end. `dink run --stages stats` does.
    """
    from dinkdata.contracts.common import dump, load
    from dinkdata.contracts.game_log import EventLog
    from dinkdata.stats.compute import compute_stats

    try:
        result = compute_stats(load(EventLog, events), run_id)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    dump(result, out)
    shipped = sum(s.shipped for s in result.stats)
    typer.echo(f"Wrote {out}: {shipped} of {len(result.stats)} stats shipped.")
    typer.echo("Serve stats aren't checked against the camera's framing. `dink run` does that.")


ball_app = typer.Typer(help="Ball clicks in CVAT: clip folders and the converter (DESIGN 9).")
app.add_typer(ball_app, name="ball")


@ball_app.command("clip")
def ball_clip(
    video_id: Annotated[str, typer.Argument(help="Video id, from `dink id video`.")],
    start: Annotated[int, typer.Option(help="First frame of the clip.")],
    split: Annotated[SplitChoice, typer.Option(help="The game's split, from the catalog.")],
    count: Annotated[int, typer.Option(help="Frames in the clip.")] = 60,
    videos: Annotated[
        Path, typer.Option(help="Local folder of videos named <video_id>.mp4, as in R2.")
    ] = Path("data/videos"),
    frames: Annotated[
        Path | None,
        typer.Option(help="The video's frames.parquet, to check against.", show_default=False),
    ] = None,
    out: Annotated[Path, typer.Option(help="Folder for clip folders.")] = Path("data/cvat"),
) -> None:
    """Write a clip's frames as JPEGs named by frame, plus manifest.json, for one CVAT task."""
    from dinkdata.ball import cvat
    from dinkdata.contracts.common import Split
    from dinkdata.contracts.frames import FRAMES

    video = videos / f"{video_id}.mp4"
    if not video.is_file():
        typer.echo(f"No video at {video}. Save it there, named by its id.", err=True)
        raise typer.Exit(code=1)
    try:
        table = FRAMES.read(frames) if frames is not None else None
        clip = cvat.export_clip(video, video_id, cast(Split, split.value), start, count, out, table)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"Wrote {len(clip.manifest.frames)} frames to {clip.folder}")
    typer.echo(f"Name the CVAT task {clip.folder.name}")


@ball_app.command("convert")
def ball_convert(
    clip: Annotated[Path, typer.Argument(help="The clip folder the CVAT task was made from.")],
    export: Annotated[Path, typer.Argument(help='The task\'s "CVAT for video 1.1" export zip.')],
    labeller: Annotated[str, typer.Option(help="Your short handle, such as robby.")],
    labels: Annotated[Path, typer.Option(help="Local folder for label files.")] = Path("labels"),
) -> None:
    """Convert a CVAT export to ball_labels, saved as a new version. Nothing is overwritten."""
    from dinkdata.ball import cvat

    try:
        made = cvat.load_clip(clip)
        rows = cvat.to_ball_labels(cvat.read_export(export), made.manifest)
        path = cvat.save_labels(rows, made.manifest.video_id, labeller, labels)
    except (ValueError, OSError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    clicked = sum(r.clicked for r in rows)
    visible = sum(r.visible for r in rows)
    typer.echo(f"{len(rows)} frames: {visible} with the ball, {clicked} clicked.")
    typer.echo(f"Wrote {path}")


@ball_app.command("train")
def ball_train(
    version: Annotated[str, typer.Option(help="The new version's name, such as v1.")],
    folder: Annotated[
        Path,
        typer.Option(help="The local folder laid out like the R2 bucket. The model goes here."),
    ] = Path("data/r2"),
    videos: Annotated[
        Path, typer.Option(help="Folder with {video_id}.mp4 and {video_id}.frames.parquet.")
    ] = Path("data/videos"),
    only: Annotated[
        list[str] | None,
        typer.Option(help="Train on this video. Repeat it for more.", show_default=False),
    ] = None,
    steps: Annotated[int, typer.Option(help="Training steps.")] = 6000,
    batch: Annotated[int, typer.Option(help="Windows of frames in a step.")] = 4,
    holdout: Annotated[
        int, typer.Option(help="Train videos to keep out of training and score at every save.")
    ] = 0,
    half: Annotated[
        bool,
        typer.Option(help="Train on half of the clips, with the same mix of camera setups."),
    ] = False,
    sure_rows: Annotated[
        str | None,
        typer.Option(
            help="Train on the rules tracker's sure rows in this run of train games, instead of "
            "on the labelled clips.",
            show_default=False,
        ),
    ] = None,
    sure_check: Annotated[
        str | None,
        typer.Option(
            help="With --sure-rows, keep only the rows where this version has its best peak.",
            show_default=False,
        ),
    ] = None,
    start_from: Annotated[
        str | None,
        typer.Option(help="Start from this version's weights.", show_default=False),
    ] = None,
    frames: Annotated[int, typer.Option(help="Frames in a window, 3 to 8.")] = 8,
    height: Annotated[int, typer.Option(help="The crop's height, a multiple of 8.")] = 576,
    width: Annotated[int, typer.Option(help="The crop's width, a multiple of 8.")] = 1024,
    channels: Annotated[int, typer.Option(help="Channels of the first convolutions.")] = 64,
    seed: Annotated[int, typer.Option(help="Seeds the weights and the random choices.")] = 0,
    device: Annotated[
        str | None,
        typer.Option(help="cuda, mps or cpu. The best one here by default.", show_default=False),
    ] = None,
) -> None:
    """Train the ball tracker on the train clips, into models/ball/{version}/ (DESIGN 6.5).

    The same command goes on after a stop. It reads only local files, and only the train split.
    """
    import re

    from dinkdata.ball.heatmap import MODELS, VERSION
    from dinkdata.ball.network import NetworkConfig
    from dinkdata.ball.train import TrainConfig, train
    from dinkdata.run.device import pick_device

    if not re.fullmatch(VERSION, version):
        typer.echo(f"--version must be a name such as v1, not {version!r}.", err=True)
        raise typer.Exit(code=1)
    try:
        shape = NetworkConfig(frames=frames, height=height, width=width, channels=channels)
        config = TrainConfig(
            network=shape,
            steps=steps,
            batch=batch,
            seed=seed,
            holdout=holdout,
            half=half,
            sure_run=sure_rows,
            sure_check=sure_check,
            start=start_from,
        )
        used = device or pick_device()
        model = train(folder, videos, version, config, device=used, only=only or (), log=typer.echo)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    typer.echo("Upload it with")
    typer.echo(
        f"  uv run --env-file .env rclone copy {shlex.quote(str(model.parent))} "
        f"r2:dinkdata/{MODELS}/{version} --immutable --exclude resume.pt"
    )


events_app = typer.Typer(help="The trained event spotter (DESIGN 6.7).", no_args_is_help=True)
app.add_typer(events_app, name="events")


@events_app.command("train")
def events_train(
    version: Annotated[str, typer.Option(help="The new version's name, such as v1.")],
    run: Annotated[
        str,
        typer.Option(help="The run with each game's ball and players, in runs/."),
    ],
    folder: Annotated[
        Path,
        typer.Option(help="The local folder laid out like the R2 bucket. The model goes here."),
    ] = Path("data/r2"),
    seed: Annotated[int, typer.Option(help="Seeds the random choices.")] = 0,
) -> None:
    """Train the event spotter on the silver labels, into models/spotter/{version}/ (DESIGN 6.7).

    It needs no GPU. It reads only local files, and stops at a game that isn't in the train split.
    """
    import re

    from dinkdata.events.train import SpotterConfig, train
    from dinkdata.events.trained import MODELS, VERSION

    if not re.fullmatch(VERSION, version):
        typer.echo(f"--version must be a name such as v1, not {version!r}.", err=True)
        raise typer.Exit(code=1)
    try:
        config = SpotterConfig(run=run, seed=seed)
        model = train(folder, version, config, log=typer.echo)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    typer.echo("Upload it with")
    typer.echo(
        f"  uv run --env-file .env rclone copy {shlex.quote(str(model.parent))} "
        f"r2:dinkdata/{MODELS}/{version} --immutable"
    )


@events_app.command("compare")
def events_compare(
    run: Annotated[
        str,
        typer.Option(help="The run with each game's ball and players, in runs/."),
    ],
    folder: Annotated[
        Path, typer.Option(help="The local folder laid out like the R2 bucket.")
    ] = Path("data/r2"),
    seed: Annotated[int, typer.Option(help="Seeds the random choices.")] = 0,
) -> None:
    """Show which inputs help the event spotter, with each camera left out in turn (DESIGN 6.7).

    It needs no GPU and writes no model. It reads only local files, and stops at a game that isn't
    in the train split.
    """
    from dinkdata.events.compare import compare, table
    from dinkdata.events.train import SpotterConfig

    try:
        rows = compare(folder, SpotterConfig(run=run, seed=seed), log=typer.echo)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    typer.echo("")
    typer.echo(table(rows))


@events_app.command("hits")
def events_hits(
    run: Annotated[
        str,
        typer.Option(help="The run with each game's ball and players, in runs/."),
    ],
    folder: Annotated[
        Path, typer.Option(help="The local folder laid out like the R2 bucket.")
    ] = Path("data/r2"),
    out: Annotated[
        Path, typer.Option(help="Where to write the hits. Finished hits are never replaced.")
    ] = Path("data/silver-hits"),
    seed: Annotated[int, typer.Option(help="Seeds the random choices.")] = 0,
) -> None:
    """Write the hits of every frame and the candidates of each silver game (#340).

    Each game is judged by a spotter trained on the games of all other cameras. It needs no GPU. It
    reads only local files, and stops at a game that isn't in the train split.
    """
    from dinkdata.events.left_out import write_left_out_hits
    from dinkdata.events.train import SpotterConfig

    try:
        write_left_out_hits(folder, out, SpotterConfig(run=run, seed=seed), log=typer.echo)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None


rallies_app = typer.Typer(help="The rally model of #340.", no_args_is_help=True)
app.add_typer(rallies_app, name="rallies")


@rallies_app.command("train")
def rallies_train(
    version: Annotated[str, typer.Option(help="The new version's name, such as v1.")],
    run: Annotated[
        str,
        typer.Option(help="The run with each game's ball and players, in runs/."),
    ],
    clips: Annotated[
        Path,
        typer.Option(help="JSON with the [start, end] seconds of each video's hand-clicked clips."),
    ],
    hits: Annotated[
        Path, typer.Option(help="The folder `dink events hits` wrote from the same run.")
    ] = Path("data/silver-hits"),
    folder: Annotated[
        Path,
        typer.Option(help="The local folder laid out like the R2 bucket. The model goes here."),
    ] = Path("data/r2"),
) -> None:
    """Train the rally model on all silver games, into models/rallies/{version}/ (#340).

    It uses the settings already picked on silver and needs no GPU. It reads only local files, and
    stops at a game that isn't in the train split. `dink run` doesn't use the model yet.
    """
    import re

    from dinkdata.events.trained import VERSION
    from dinkdata.players.play_saved import MODELS
    from dinkdata.players.play_train import read_clips, train

    if not re.fullmatch(VERSION, version):
        typer.echo(f"--version must be a name such as v1, not {version!r}.", err=True)
        raise typer.Exit(code=1)
    try:
        model = train(folder, version, run, read_clips(clips), hits, log=typer.echo)
    except (OSError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    typer.echo("Upload it with")
    typer.echo(
        f"  uv run --env-file .env rclone copy {shlex.quote(str(model.parent))} "
        f"r2:dinkdata/{MODELS}/{version} --immutable"
    )


highlights_app = typer.Typer(help="Reel player data and the on-request MP4 renderer (DESIGN 6.12).")
app.add_typer(highlights_app, name="highlights")


@highlights_app.command("build")
def highlights_build(
    picks: Annotated[Path, typer.Option(help="Hand-written rally list (RallyList JSON).")],
    rallies: Annotated[Path, typer.Option(help="rallies.json labels for the same video.")],
    out: Annotated[Path, typer.Option(help="Where to write highlights.json.")] = Path(
        "highlights.json"
    ),
) -> None:
    """Build highlights.json from a hand-written rally list and rallies.json (M0, no selector)."""
    from dinkdata.contracts.common import dump, load
    from dinkdata.contracts.rallies import RallyLabels
    from dinkdata.highlights.build import RallyList, build_highlights

    try:
        rally_list = load(RallyList, picks)
        labels = load(RallyLabels, rallies)
        highlights = build_highlights(rally_list, labels)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    dump(highlights, out)
    typer.echo(f"Wrote {out}")


@highlights_app.command("render")
def highlights_render(
    highlights: Annotated[Path, typer.Option(help="highlights.json to render from.")],
    video: Annotated[Path, typer.Option(help="The game's video.")],
    game_number: Annotated[int, typer.Option(help="Game number shown on the title card.")],
    date: Annotated[str, typer.Option(help="Date shown on the title card, YYYY-MM-DD.")],
    out_dir: Annotated[Path, typer.Option(help="Folder for the rendered MP4s.")] = Path(
        "out/highlights"
    ),
    photo: Annotated[
        Path | None, typer.Option(help="Player's photo crop for the title card.")
    ] = None,
    game: Annotated[str | None, typer.Option(help="Only render this game id, such as g1.")] = None,
    player: Annotated[
        str | None, typer.Option(help="Only render this player id, such as p1.")
    ] = None,
) -> None:
    """Render one reel, or every reel, to an MP4 (DESIGN 6.12 point 4). Run this on request."""
    import datetime as dt

    from dinkdata.contracts.common import load
    from dinkdata.contracts.highlights import Highlights
    from dinkdata.highlights.render import FfmpegError, RenderError, TitleCard, render_reel

    try:
        parsed_date = dt.date.fromisoformat(date)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    data = load(Highlights, highlights)
    reels = [
        r
        for r in data.reels
        if (game is None or r.game_id == game) and (player is None or r.player_id == player)
    ]
    if not reels:
        typer.echo("No matching reel in that highlights.json.", err=True)
        raise typer.Exit(code=1)
    out_dir.mkdir(parents=True, exist_ok=True)
    card = TitleCard(photo_crop=photo, game_number=game_number, date=parsed_date)
    for reel in reels:
        mp4_path = out_dir / f"{reel.game_id}_{reel.player_id}.mp4"
        try:
            render_reel(video, reel, card, mp4_path)
        except (FfmpegError, RenderError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=1) from None
        typer.echo(f"Wrote {mp4_path}")


@highlights_app.command("player")
def highlights_player(
    highlights: Annotated[Path, typer.Option(help="highlights.json to read.")],
    game: Annotated[str, typer.Option(help="Game id, such as g1.")],
    player: Annotated[str, typer.Option(help="Player id, such as p1.")],
    video: Annotated[
        Path,
        typer.Option(help="Local MP4 of the same video, to read when its first frame starts."),
    ],
    video_src: Annotated[str, typer.Option(help="URL or path the browser should play from.")],
    out: Annotated[Path, typer.Option(help="Where to write the HTML page.")] = Path(
        "out/reel.html"
    ),
) -> None:
    """Write a simple web page that plays one reel's clips from clip times (DESIGN 6.12 point 1)."""
    from dinkdata.contracts.common import load
    from dinkdata.contracts.highlights import Highlights
    from dinkdata.highlights.player import write_player_page
    from dinkdata.video.reader import first_timestamp

    data = load(Highlights, highlights)
    reel = next((r for r in data.reels if r.game_id == game and r.player_id == player), None)
    if reel is None:
        typer.echo(f"No reel for {game}/{player} in {highlights}.", err=True)
        raise typer.Exit(code=1)
    if not video.is_file():
        typer.echo(f"No video at {video}.", err=True)
        raise typer.Exit(code=1)
    write_player_page(reel, video_src, out, first_timestamp=first_timestamp(video))
    typer.echo(f"Wrote {out}")


@app.callback()
def main() -> None:
    """DinkData: turn PickleCam recordings into per-player stats and highlight reels."""


@app.command()
def version() -> None:
    """Print the installed dinkdata version."""
    typer.echo(_pkg_version("dinkdata"))


if __name__ == "__main__":
    app()
