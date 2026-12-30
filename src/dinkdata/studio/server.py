"""The studio's local server. The page shows the video and sends marks; Python does the rest.

Start it with `dink studio --rallies <video_id>` for rally mode, `dink studio --label
<video_id>` for events mode, `dink studio --feet <video_id>` for foot mode or `dink studio
--named-feet <video_id>` for named foot mode, each with `--labeller <handle>`. It listens on
127.0.0.1 only, and the video's file name never reaches the page or a label file.

`dink calibrate <camera_id>` starts Calibrate mode, which `create_calibrate_app` builds. It
shows a median picture of one of the camera's videos, fits the clicks and saves a versioned
calibration (`dinkdata.studio.calibrate`).

Rally mode plays the video in the browser, which needs no exact frames. The browser counts time
from the file's own zero, which can be up to about a second before the first frame. So the session
gives the page `first_timestamp`, and the page's `VideoClock` (`static/clock.js`) turns one into
the other.

Events mode and both foot modes serve each frame exactly, by index, from the video reader. Every
`t` they save comes from the frame's timestamp (`dinkdata.studio.frames`). Saves are validated
against the contracts, written locally as a new version (`dinkdata.studio.store`), then uploaded
to R2 (`dinkdata.studio.sync`).
"""

import base64
import binascii
import io
import logging
import re
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, TypeVar

import pyarrow.parquet as pq
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from dinkdata.contracts.common import (
    CAMERA_ID_PATTERN,
    VIDEO_ID_PATTERN,
    Frame,
    PlayerId,
    Seconds,
    Split,
    load,
    to_json,
)
from dinkdata.contracts.feet import FOOT_LABELS, PLAYERS_PER_FRAME
from dinkdata.contracts.frames import FRAMES, check_log_frames
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.named_feet import NAMED_FOOT_LABELS
from dinkdata.contracts.rallies import RallyLabels
from dinkdata.contracts.tables import column
from dinkdata.data.r2 import ListingStore, RcloneError
from dinkdata.studio import calibrate, events, feet, named_feet, rally, store, sync
from dinkdata.studio import silver as silver_labels
from dinkdata.video import median as video_median

logger = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
R2_FAILED = "R2 didn't answer. The studio's terminal has the details."
MAX_CROP_BYTES = 2_000_000
_PNG = b"\x89PNG\r\n\x1a\n"
_PLAYERS: tuple[PlayerId, ...] = ("p1", "p2", "p3", "p4")
_HANDLE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")

Mode = Literal["rally", "events", "feet", "named_feet"]
T = TypeVar("T")


class Crop(BaseModel):
    player: PlayerId
    t: Seconds
    png_base64: str = Field(description="The cropped PNG, base64 encoded.")


class BoundaryRequest(BaseModel):
    """R, S or D: the playhead as a frame when paused, or as the page's `t` while playing.
    S and D send `field`, so only the nearest start or the nearest end moves."""

    marks: events.Marks
    frame: Frame | None = None
    t: Seconds | None = None
    field: events.Boundary | None = None


class R2:
    """The upload state of one label folder. With no store, labels stay local."""

    def __init__(self, labels_store: sync.LabelStore | None, labels: Path, folder: str) -> None:
        self.store = labels_store
        self.labels = labels
        self.folder = folder
        self.error: str | None = None

    def pull(self) -> None:
        self._run(sync.pull)

    def push(self) -> bool:
        """Upload what R2 lacks. True if everything is in R2 afterwards."""
        return self._run(sync.push) is not None

    def status(self) -> dict[str, Any]:
        if self.store is None:
            return {"on": False, "pending": None, "error": None}
        return {"on": True, "pending": self._run(sync.pending), "error": self.error}

    def _run(self, action: Callable[[sync.LabelStore, Path, str], T]) -> T | None:
        if self.store is None:
            return None
        try:
            result = action(self.store, self.labels, self.folder)
        except (RcloneError, OSError) as error:
            logger.warning("R2 failed for %s: %s", self.folder, error)
            self.error = R2_FAILED
            return None
        self.error = None
        return result


def create_app(
    video: Path,
    video_id: str,
    labeller: str,
    labels: Path,
    *,
    mode: Mode = "rally",
    frames: Path | None = None,
    store: sync.LabelStore | None = None,
    rallies_from: str | None = None,
    split: Split | None = None,
    count: int = feet.COUNT,
    silver: bool = False,
) -> FastAPI:
    """The studio app for one video, one labeller and one mode.

    `frames` is the video's frames.parquet, which events and both foot modes need. `store` is
    R2, or None to keep labels local. `rallies_from` is whose rally gold events and both foot
    modes build on, by default the labeller's own. Both foot modes also need the video's
    `split`, which every click carries. Foot mode clicks up to `count` serve frames, and named
    foot mode up to `count` frames spread through the rallies.

    With `silver`, events mode starts from Claude's draft instead of rally gold and saves silver
    labels, which need no winner. It needs the video's `split`, which must be train.
    """
    if not re.fullmatch(VIDEO_ID_PATTERN, video_id):
        raise ValueError(f"not a video id: {video_id!r}. Make one with `dink id video`.")
    for handle in (labeller, rallies_from):
        if handle is not None and not _HANDLE.fullmatch(handle):
            raise ValueError(f"a labeller must be a short lowercase handle, not {handle!r}")
    if not video.is_file():
        raise ValueError(f"no video at {video}. Save it there, named by its id.")
    if silver:
        if mode != "events":
            raise ValueError("silver labels are reviewed in events mode only")
        if rallies_from is not None:
            raise ValueError("silver starts from Claude's draft, not from anyone's rally gold")
        silver_labels.require_train(video_id, split)
    if mode == "rally":
        return _rally_app(video, video_id, labeller, labels, store)
    if mode in ("feet", "named_feet"):
        if split is None:
            raise ValueError("foot mode needs the video's split, from the catalog")
        return _feet_app(
            video,
            video_id,
            labeller,
            labels,
            frames,
            store,
            rallies_from,
            split,
            count,
            named=mode == "named_feet",
        )
    return _events_app(
        video, video_id, labeller, labels, frames, store, rallies_from, silver=silver
    )


REVALIDATE = "no-cache"
"""Every mode runs on the same port and serves its page at /. Without this rule a browser may
reuse one mode's page in another, such as rally mode's video player in foot mode."""


class _RevalidatedFiles(StaticFiles):
    """Static files the browser checks with the studio before each use."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = REVALIDATE
        return response


def _base_app(page: str, lifespan: Callable[[FastAPI], Any] | None = None) -> FastAPI:
    app = FastAPI(title="DinkData studio", docs_url=None, redoc_url=None, lifespan=lifespan)
    app.mount("/static", _RevalidatedFiles(directory=STATIC), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / page, headers={"Cache-Control": REVALIDATE})

    return app


def _video_route(app: FastAPI, video: Path) -> None:
    @app.get("/video")
    def get_video() -> FileResponse:
        # No filename, so the response carries no Content-Disposition with the file's name.
        # Every game is served at this same URL, so the browser must revalidate its copy.
        return FileResponse(video, media_type="video/mp4", headers={"Cache-Control": "no-cache"})


def _frame_route(app: FastAPI, video_id: str, source: Any) -> None:
    """GET /api/frame/{video_id}/{index}: one exact frame as a JPEG, from a `FrameSource`."""

    # The video id is in the path because the studio always runs on the same port: a picture
    # the browser cached for one game must never answer for the same index in another.
    @app.get("/api/frame/{for_video}/{index}")
    def frame(for_video: str, index: int) -> Response:
        if for_video != video_id:
            raise HTTPException(404, "that frame belongs to another video")
        if not 0 <= index < len(source):
            raise HTTPException(404, f"frame {index} is outside the video's {len(source)} frames")
        # A frame's picture never changes, so the browser may keep it.
        headers = {"Cache-Control": "private, max-age=86400, immutable"}
        return Response(source.jpeg(index), media_type="image/jpeg", headers=headers)


def _errors(error: ValidationError) -> list[str]:
    return [str(e["msg"]).removeprefix("Value error, ") for e in error.errors()]


# ---- rally mode ----


def _rally_app(
    video: Path, video_id: str, labeller: str, labels: Path, labels_store: sync.LabelStore | None
) -> FastAPI:
    from dinkdata.video.reader import first_timestamp  # needs the cv extra

    folder = store.rally_folder(labels, video_id, labeller)
    r2 = R2(labels_store, labels, str(folder.relative_to(labels)))
    video_first_timestamp = first_timestamp(video)
    app = _base_app("rally.html")
    _video_route(app, video)

    @app.get("/api/session")
    def session() -> dict[str, Any]:
        path = store.latest(folder, ".json")
        marks = rally.from_labels(load(RallyLabels, path)) if path else rally.Marks()
        return {
            "video_id": video_id,
            "labeller": labeller,
            "first_timestamp": video_first_timestamp,
            "version": len(store.versions(folder, ".json")),
            "marks": marks.model_dump(mode="json"),
            "crops": [p for p in _PLAYERS if store.latest(_crops(p), ".png")],
        }

    @app.post("/api/check")
    def check(marks: rally.Marks) -> rally.Review:
        return rally.review(marks)

    @app.post("/api/save")
    def save(marks: rally.Marks) -> JSONResponse:
        try:
            labels_model = rally.to_labels(marks, video_id, labeller)
        except rally.IncompleteMarks as error:
            return JSONResponse({"errors": error.problems}, status_code=422)
        except ValidationError as error:
            return JSONResponse({"errors": _errors(error)}, status_code=422)
        r2.pull()
        path = store.write_new_version(folder, to_json(labels_model).encode(), ".json")
        red = sum(v.red for v in rally.review(marks).rallies)
        return JSONResponse(
            {
                "version": int(path.stem[1:]),
                "path": str(path.relative_to(labels)),
                "red": red,
                "uploaded": r2.push(),
                "r2_on": r2.store is not None,
                "r2_error": r2.error,
            }
        )

    @app.post("/api/crops")
    def save_crop(crop: Crop) -> dict[str, Any]:
        try:
            data = base64.b64decode(crop.png_base64, validate=True)
        except binascii.Error:
            raise HTTPException(422, "the crop isn't base64") from None
        if not data.startswith(_PNG) or len(data) > MAX_CROP_BYTES:
            raise HTTPException(422, "the crop must be a PNG under 2 MB")
        path = store.write_new_version(_crops(crop.player), data, ".png")
        return {"version": int(path.stem[1:]), "uploaded": r2.push()}

    @app.get("/api/crops/{player}")
    def get_crop(player: PlayerId) -> FileResponse:
        path = store.latest(_crops(player), ".png")
        if path is None:
            raise HTTPException(404, f"no crop for {player} yet")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})

    def _crops(player: PlayerId) -> Path:
        return store.crop_folder(labels, video_id, labeller, player)

    return app


# ---- events mode ----


def _events_app(
    video: Path,
    video_id: str,
    labeller: str,
    labels: Path,
    frames: Path | None,
    labels_store: sync.LabelStore | None,
    rallies_from: str | None,
    *,
    silver: bool = False,
) -> FastAPI:
    from dinkdata.studio.frames import FrameSource  # needs the cv extra

    if frames is None or not frames.is_file():
        raise ValueError(f"events mode needs the video's frames.parquet, not {frames}")
    source_handle = store.DRAFTER if silver else rallies_from or labeller
    if silver:
        basis_folder = store.silver_draft_folder(labels, video_id)
        events_folder = store.silver_folder(labels, video_id, labeller)
    else:
        basis_folder = store.rally_folder(labels, video_id, source_handle)
        events_folder = labels / store.GOLD_EVENTS / video_id / labeller
    basis_r2 = R2(labels_store, labels, str(basis_folder.relative_to(labels)))
    r2 = R2(labels_store, labels, str(events_folder.relative_to(labels)))
    basis_r2.pull()
    basis_state: dict[str, Any] = {
        "refreshed": basis_r2.store is not None and basis_r2.error is None,
        "error": basis_r2.error,
    }
    r2.pull()
    table = FRAMES.read(frames)
    crops: dict[str, str | None] = {}
    drafts: list[EventLog] = []
    if silver:
        basis_source, basis_state["version"] = silver_labels.load_draft(labels, video_id)
        wrong = check_log_frames(basis_source, table)
        if wrong:
            raise ValueError(f"the draft doesn't fit the video's frames.parquet: {wrong[0]}")
        crops = {p.id: p.crop for p in basis_source.players}
        drafts = silver_labels.load_every_draft(labels, video_id)
    else:
        basis_source, basis_state["version"] = _load_gold(
            basis_folder, labels_store, labels, video_id, source_handle
        )
        for p in _PLAYERS:
            crop = store.latest(store.crop_folder(labels, video_id, source_handle, p), ".png")
            crops[p] = str(Path("labels") / crop.relative_to(labels)) if crop else None

    source = FrameSource(video, table)
    footage = events.Footage(
        video_id=video_id,
        times=source.times,
        fps_nominal=source.fps_nominal,
        dropped_frames=int(column(table, "dropped_before").sum()),
        width=source.width,
        height=source.height,
    )
    basis = events.Basis(basis_source, footage)
    gold_versions = [] if silver else [events.Basis(g, footage) for g in _every_gold(basis_folder)]
    r2.push()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        source.close()

    app = _base_app("events.html", lifespan)
    _video_route(app, video)

    @app.get("/api/session")
    def session() -> dict[str, Any]:
        path = store.latest(events_folder, ".json")
        saved = load(EventLog, path) if path else None
        marks = events.merge(basis, saved, drafts, gold_versions)
        return {
            "video_id": video_id,
            "labeller": labeller,
            "rallies_from": source_handle,
            "rally_gold": None if silver else basis_state,
            "draft": basis_state if silver else None,
            "frame_url": f"/api/frame/{video_id}",
            "first_timestamp": source.first_timestamp,
            "version": len(store.versions(events_folder, ".json")),
            "frames": len(source),
            "width": source.width,
            "height": source.height,
            "r2": r2.status(),
            "marks": marks.model_dump(mode="json"),
            "review": events.review(marks, basis).model_dump(mode="json"),
        }

    @app.get("/api/frames")
    def frame_times() -> dict[str, list[float]]:
        return {"t": source.times}

    _frame_route(app, video_id, source)

    @app.get("/api/snap")
    def snap(t: Seconds) -> dict[str, Any]:
        index = footage.nearest(t)
        return {"frame": index, "t": source.times[index]}

    @app.post("/api/check")
    def check(marks: events.Marks) -> events.Review:
        return events.review(marks, basis)

    @app.post("/api/boundary")
    def boundary(request: BoundaryRequest) -> dict[str, Any]:
        if request.frame is not None:
            at = min(request.frame, basis.last)
        elif request.t is not None:
            at = footage.nearest(request.t)
        else:
            raise HTTPException(422, "send the playhead's frame or t")
        try:
            index, field = events.boundary_near(request.marks, basis, at, request.field)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        return {"rally": index, "field": field, "frame": at}

    @app.post("/api/save")
    def save(marks: events.Marks) -> JSONResponse:
        try:
            log = events.to_log(marks, basis, crops)
        except events.IncompleteMarks as error:
            return JSONResponse({"errors": error.problems}, status_code=422)
        except ValidationError as error:
            return JSONResponse({"errors": _errors(error)}, status_code=422)
        r2.pull()
        path = store.write_new_version(events_folder, to_json(log).encode(), ".json")
        rallies = [r for g in log.games for r in g.rallies]
        return JSONResponse(
            {
                "version": int(path.stem[1:]),
                "path": str(path.relative_to(labels)),
                "reviewed": sum(r.reviewed for r in rallies),
                "rallies": len(rallies),
                "uploaded": r2.push(),
                "r2_on": r2.store is not None,
                "r2_error": r2.error,
            }
        )

    return app


def _load_gold(
    folder: Path,
    labels_store: sync.LabelStore | None,
    labels: Path,
    video_id: str,
    handle: str,
) -> tuple[RallyLabels, int]:
    """The latest rally gold in `folder`, and its version."""
    path = store.latest(folder, ".json")
    if path is None:
        try:
            found = sync.handles(labels_store, labels, store.GOLD_RALLIES, video_id)
        except RcloneError:
            found = sync.handles(None, labels, store.GOLD_RALLIES, video_id)
        others = (
            f" Rally gold exists from {', '.join(found)}: pass --rallies-from." if found else ""
        )
        raise ValueError(
            f"events mode builds on rally gold, and {handle} has none for {video_id}. Label "
            f"its rallies first with `dink studio --rallies {video_id}`.{others}"
        )
    try:
        return load(RallyLabels, path), int(path.stem[1:])
    except ValidationError as error:
        raise ValueError(
            f"{path.relative_to(labels)} isn't valid rally gold ({_errors(error)[0]}). If it is "
            "v1, run `dink contracts upgrade-rallies`."
        ) from None


def _every_gold(folder: Path) -> list[RallyLabels]:
    """Every version of the rally gold in `folder` that loads. Events mode never opened on a
    broken old one, so no saved rally came from it."""
    found = []
    for n in store.versions(folder, ".json"):
        try:
            found.append(load(RallyLabels, folder / f"v{n}.json"))
        except ValidationError:
            continue
    return found


# ---- foot mode ----


FEET_HELP = "The latest saved foot clicks aren't valid, so the studio won't build on them: "
NAMED_FEET_HELP = (
    "The latest saved named foot clicks aren't valid, so the studio won't build on them: "
)


def _feet_app(
    video: Path,
    video_id: str,
    labeller: str,
    labels: Path,
    frames: Path | None,
    labels_store: sync.LabelStore | None,
    rallies_from: str | None,
    split: Split,
    count: int,
    *,
    named: bool = False,
) -> FastAPI:
    """Foot mode, or with `named` named foot mode. Both click 4 players on frames planned from
    rally gold. Named foot mode plans frames through the rallies, names each player, tells the
    page each frame's game and gold server, and serves the video for the play-around button."""
    from dinkdata.studio.frames import FrameSource  # needs the cv extra

    if frames is None or not frames.is_file():
        raise ValueError(f"foot mode needs the video's frames.parquet, not {frames}")
    source_handle = rallies_from or labeller
    gold_folder = store.rally_folder(labels, video_id, source_handle)
    kind = store.NAMED_FEET if named else store.FEET
    feet_folder = labels / kind / video_id / labeller
    gold_r2 = R2(labels_store, labels, str(gold_folder.relative_to(labels)))
    gold_r2.pull()
    gold_refreshed = gold_r2.store is not None and gold_r2.error is None
    r2 = R2(labels_store, labels, str(feet_folder.relative_to(labels)))
    r2.pull()
    gold, gold_version = _load_gold(gold_folder, labels_store, labels, video_id, source_handle)
    table = FRAMES.read(frames)
    source = FrameSource(video, table)
    planned = (named_feet.plan if named else feet.plan)(gold, source.times, count)
    r2.push()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        source.close()

    app = _base_app("named_feet.html" if named else "feet.html", lifespan)
    _frame_route(app, video_id, source)
    if named:
        _video_route(app, video)

    def saved_frames() -> list[feet.FrameMarks] | list[named_feet.FrameMarks]:
        path = store.latest(feet_folder, ".parquet")
        try:
            if named:
                marks = (
                    named_feet.from_table(NAMED_FOOT_LABELS.read(path))
                    if path
                    else named_feet.Marks(frames=[])
                )
                return named_feet.session_frames(planned, marks)
            saved = feet.from_table(FOOT_LABELS.read(path)) if path else feet.Marks(frames=[])
            return feet.session_frames(planned, saved)
        except ValueError as error:
            raise HTTPException(422, f"{NAMED_FEET_HELP if named else FEET_HELP}{error}") from None

    def frame_info(frame: int) -> dict[str, Any]:
        t = source.times[frame]
        info: dict[str, Any] = {"t": t, "planned": frame in planned}
        if named:
            info.update(named_feet.context(gold, t)._asdict())
        return info

    @app.get("/api/session")
    def session() -> dict[str, Any]:
        return {
            "mode": "named_feet" if named else "feet",
            "video_id": video_id,
            "labeller": labeller,
            "split": split,
            "rallies_from": source_handle,
            "rally_gold_version": gold_version,
            "rally_gold_refreshed": gold_refreshed,
            "frame_url": f"/api/frame/{video_id}",
            "frame_count": len(source),
            "width": source.width,
            "height": source.height,
            "version": len(store.versions(feet_folder, ".parquet")),
            "r2": r2.status(),
            "video_url": "/video" if named else None,
            "first_timestamp": source.first_timestamp if named else None,
            "frames": [
                {**f.model_dump(mode="json"), **frame_info(f.frame)}
                for f in saved_frames()
                if f.frame < len(source)
            ],
        }

    if named:

        @app.post("/api/save")
        def save_named(marks: named_feet.Marks) -> JSONResponse:
            return save(marks)

    else:

        @app.post("/api/save")
        def save_feet(marks: feet.Marks) -> JSONResponse:
            return save(marks)

    def save(marks: feet.Marks | named_feet.Marks) -> JSONResponse:
        try:
            if isinstance(marks, named_feet.Marks):
                labels_table = named_feet.to_table(marks, source.times, split)
            else:
                labels_table = feet.to_table(marks, source.times, split)
        except ValueError as error:
            return JSONResponse({"errors": [str(error)]}, status_code=422)
        buffer = io.BytesIO()
        pq.write_table(labels_table, buffer)
        r2.pull()
        path = store.write_new_version(feet_folder, buffer.getvalue(), ".parquet")
        return JSONResponse(
            {
                "version": int(path.stem[1:]),
                "path": str(path.relative_to(labels)),
                "finished": sum(len(f.feet) == PLAYERS_PER_FRAME for f in marks.frames),
                "frames": len(marks.frames),
                "uploaded": r2.push(),
                "r2_on": r2.store is not None,
                "r2_error": r2.error,
            }
        )

    return app


# ---- calibrate mode ----


def create_calibrate_app(
    video: Path,
    frames: Path,
    camera_id: str,
    video_id: str,
    labeller: str,
    cameras: Path,
    *,
    store: ListingStore | None = None,
    start: calibrate.Start | None = None,
) -> FastAPI:
    """Calibrate mode for one camera, on one of its videos and its frames.parquet.

    Saves go to `cameras/{camera_id}/v{n}/` and, with a `store`, to R2 first, and then set
    the setup on the camera's catalog rows. The median picture is made here, before the
    server starts, so the page never waits for it. The page starts from `start`, which
    `dink calibrate --from` reads, or else from the latest version's overlay rectangles.
    """
    from dinkdata.studio.frames import FrameSource, jpeg  # needs the cv extra

    if not re.fullmatch(CAMERA_ID_PATTERN, camera_id):
        raise ValueError(f"not a camera id: {camera_id!r}. Camera ids look like c_ and 16 hex.")
    if not re.fullmatch(VIDEO_ID_PATTERN, video_id):
        raise ValueError(f"not a video id: {video_id!r}. Make one with `dink id video`.")
    if not _HANDLE.fullmatch(labeller):
        raise ValueError(f"a labeller must be a short lowercase handle, not {labeller!r}")
    if not video.is_file() or not frames.is_file():
        raise ValueError(f"calibrate mode needs {video.name} and its frames.parquet")
    if start is None:
        latest = calibrate.starting_point(camera_id, cameras=cameras, store=store)
        if isinstance(latest, calibrate.Refusal):
            raise ValueError(latest.message)
        start = latest

    table = FRAMES.read(frames)
    source = FrameSource(video, table)
    try:
        sampled = video_median.sample_frames(len(source))
        median = jpeg(video_median.median_picture(video, table, sampled))
    except BaseException:
        source.close()
        raise
    size = (source.width, source.height)
    if start.image_size is not None and start.image_size != size:
        if start.from_version is not None:
            source.close()
            w, h = start.image_size
            raise ValueError(
                f"v{start.from_version} was clicked on a {w}x{h} picture, but {video_id} is "
                f"{size[0]}x{size[1]}. Pick a {w}x{h} video of the camera with --video."
            )
        # Rectangles from a picture of another size would land in the wrong place.
        start = calibrate.Start()
    page_start = start.model_dump(mode="json", include={"from_version", "rects_from", "clicks"})
    folder = cameras / camera_id
    pictures = f"/api/picture/{camera_id}/{video_id}"

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        source.close()

    app = _base_app("calibrate.html", lifespan)

    @app.get("/api/session")
    def session() -> dict[str, Any]:
        return {
            "camera_id": camera_id,
            "video_id": video_id,
            "labeller": labeller,
            "width": source.width,
            "height": source.height,
            "frames": sampled,
            "median_url": f"{pictures}/median",
            "frame_url": f"{pictures}/frame",
            "versions": calibrate.local_versions(folder),
            "r2": {"on": store is not None},
            "diagram": calibrate.diagram(),
            "start": page_start,
        }

    # The camera and video ids are in the path because the studio always runs on the same
    # port: a picture the browser cached for one camera must never answer for another.
    def _check(for_camera: str, for_video: str) -> None:
        if (for_camera, for_video) != (camera_id, video_id):
            raise HTTPException(404, "that picture belongs to another camera or video")

    cached = {"Cache-Control": "private, max-age=86400, immutable"}

    @app.get("/api/picture/{for_camera}/{for_video}/median")
    def median_picture(for_camera: str, for_video: str) -> Response:
        _check(for_camera, for_video)
        return Response(median, media_type="image/jpeg", headers=cached)

    @app.get("/api/picture/{for_camera}/{for_video}/frame/{index}")
    def single_frame(for_camera: str, for_video: str, index: int) -> Response:
        _check(for_camera, for_video)
        if not 0 <= index < len(source):
            raise HTTPException(404, f"frame {index} is outside the video's {len(source)} frames")
        return Response(source.jpeg(index), media_type="image/jpeg", headers=cached)

    def _refused(refusal: calibrate.Refusal) -> JSONResponse:
        # A refusal's message is page text built in calibrate.py, never an exception's.
        body = {"errors": [refusal.message], "version": refusal.version}
        return JSONResponse(body, status_code=refusal.status)

    def _fit(clicks: calibrate.Clicks) -> Any:
        """The clicks as a record and its fit, or a 422 response that says what is wrong."""
        try:
            record = calibrate.to_clicks(
                clicks,
                camera_id=camera_id,
                video_id=video_id,
                version=1,
                frames=sampled,
                image_size=size,
                labeller=labeller,
            )
        except ValidationError as error:
            return JSONResponse({"errors": _errors(error)}, status_code=422)
        result = calibrate.fit(record, clicks.setup)
        if isinstance(result, calibrate.Refusal):
            return _refused(result)
        return record, result

    @app.post("/api/fit", response_model=None)
    def fit(clicks: calibrate.Clicks) -> JSONResponse | dict[str, Any]:
        fitted = _fit(clicks)
        if isinstance(fitted, JSONResponse):
            return fitted
        return calibrate.view(fitted[1])

    @app.post("/api/save", response_model=None)
    def save(clicks: calibrate.Clicks) -> JSONResponse | dict[str, Any]:
        if clicks.setup is None:
            return _refused(calibrate.Refusal(calibrate.NO_SETUP))
        fitted = _fit(clicks)
        if isinstance(fitted, JSONResponse):
            return fitted
        record, result = fitted
        n = calibrate.save(record, result, cameras=cameras, store=store)
        if isinstance(n, calibrate.Refusal):
            return _refused(n)
        rows = None
        if store is not None:
            rows = calibrate.set_catalog_setup(store, camera_id, clicks.setup, saved=n)
            if isinstance(rows, calibrate.Refusal):
                return _refused(rows)
        return {
            "version": n,
            "path": f"{camera_id}/v{n}",
            "uploaded": store is not None,
            "catalog_rows": rows,
        }

    return app
