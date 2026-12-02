"""Calibrate mode: clicks on a camera's picture in, a versioned calibration out (DESIGN 6.3).

The page shows the per-pixel median of about 25 frames spread across one of the camera's
videos, which removes the players, or a single frame when the median blurs a line. A person
clicks the named keypoints, 3 to 5 points along each court line and the net tops, in
full-resolution video pixels. This module turns those clicks into a `camera_clicks/v1`
record, fits it with `dinkdata.court.solver`, and gives the page what it draws: the fitted
court's line centres, each keypoint's held-back error and the 3 worst keypoints. A fit also
suggests the camera setup from the fitted pose (`dinkdata.court.setups`). With no setup
picked, the fit uses the suggestion. The person confirms or overrides it, and a save needs one.

Saves go through `save`: R2 first with `dinkdata.data.r2.put_new_version`, so a version is
never replaced and a refused number moves on to the next, then the same files to the local
`data/cameras/{camera_id}/v{n}/`. Last, the setup goes on every catalog row of the camera,
with the conditional write that ingest uses. With R2 off, the save numbers after the local
versions only and the catalog isn't touched.

`starting_point` says what the page starts with: the latest version's overlay rectangles, or
all of a saved version's clicks for `dink calibrate --from v<n>`. Both save a new version.
"""

import dataclasses
import datetime as dt
import logging
import re
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

import numpy as np
import pyarrow as pa
from pydantic import Field, ValidationError

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.camera_clicks import (
    COURT_LINES,
    FLOOR_KEYPOINTS,
    NET_TOPS,
    CameraClicks,
    CourtLine,
    FloorKeypoint,
    LinePoints,
    NetTop,
    Pixel,
    Rect,
)
from dinkdata.contracts.catalog import CatalogRow
from dinkdata.contracts.common import CAMERA_ID_PATTERN, CameraSetup, Frame, StrictModel, to_json
from dinkdata.court.floor import court_to_image
from dinkdata.court.keypoints import COURT_LINE_ENDS, KEYPOINTS, NET_HEIGHT_CENTRE, KeypointName
from dinkdata.court.setups import height_ft, suggest_setup, yaw_deg
from dinkdata.court.solver import (
    MIN_HELD_BACK_LINES,
    MIN_KEYPOINTS,
    CalibrationError,
    CalibrationFit,
    CameraBelowFloor,
    CameraBeyondNet,
    CollinearKeypoints,
    FitDidNotConverge,
    FoldingLens,
    HeldBackErrorUndefined,
    TooFewKeypoints,
    line_centre,
    setup_warnings,
    solve,
)
from dinkdata.court.zones import CENTRE_X, NET_Y, WIDTH
from dinkdata.data import ingest, r2

SAMPLES = 25
"""Frames in the median picture, spread evenly across the video."""
WORST = 3
"""The keypoints with the largest held-back error that the page lists."""
LINE_SAMPLES = 64
"""Points per fitted court line in the overlay, enough to show the lens bend."""
NET_SAMPLES = 33
"""Points along the fitted net top in the overlay."""
LINE_POINTS_MIN = 3
"""The fewest points the page takes along a court line before Enter moves on."""
LINE_POINTS_MAX = 5
"""The page moves to the next step after this many points along a court line."""
CAMERAS = "cameras"
"""The R2 folder of calibrations, laid out as the local `data/cameras/`."""

_VERSION = re.compile(r"v([1-9][0-9]*)")


class Clicks(StrictModel):
    """What the page sends to fit or save. Pixels are full-resolution video pixels."""

    keypoints: dict[FloorKeypoint, Pixel] = Field(default_factory=dict)
    net_tops: dict[NetTop, Pixel] = Field(default_factory=dict)
    line_points: dict[CourtLine, LinePoints] = Field(default_factory=dict)
    overlay_rects: list[Rect] = Field(default_factory=list)
    single_frame: Frame | None = None
    setup: CameraSetup | None = Field(
        default=None,
        description="The camera setup the person picked. A fit without one uses the "
        "suggestion. A save needs one.",
    )


logger = logging.getLogger(__name__)

TERMINAL = "The studio's terminal has the details."
NO_SETUP = "Pick the camera setup, or confirm the suggested one, before you save."

# What the page shows for each solver refusal. The solver's own message stays in the log,
# because only text written here may reach the page. The base class comes last.
REFUSALS: dict[type[CalibrationError], str] = {
    TooFewKeypoints: (
        f"The fit needs at least {MIN_KEYPOINTS} floor keypoints. Click more keypoints."
    ),
    CollinearKeypoints: (
        f"The fit needs {MIN_KEYPOINTS} floor keypoints with no 3 on one line. "
        f"Click a keypoint off that line. {TERMINAL}"
    ),
    HeldBackErrorUndefined: (
        "With this few floor keypoints the held-back error is undefined. Click another "
        f"keypoint, or points along at least {MIN_HELD_BACK_LINES} court lines. {TERMINAL}"
    ),
    CameraBelowFloor: (
        "The fit puts the camera below the floor. Names are probably swapped between left "
        f"and right or near and far. Check the keypoint names. {TERMINAL}"
    ),
    CameraBeyondNet: (
        "The fit puts the camera on the far side of the net. Names are probably swapped both "
        f"between left and right and between near and far. Check the keypoint names. {TERMINAL}"
    ),
    FoldingLens: (
        "The fitted lens folds inside the clicks. A click far from the centre is probably "
        f"misplaced or misnamed. {TERMINAL}"
    ),
    FitDidNotConverge: (
        f"The fit didn't converge. Check the clicks for a misplaced or misnamed point. {TERMINAL}"
    ),
    CalibrationError: f"The solver refused these clicks. {TERMINAL}",
}


@dataclass(frozen=True)
class Refusal:
    """A fit or save that failed, as the page shows it.

    `message` is built only from this module's text, versions and paths, never from an
    exception, so no cause's text reaches the page. The cause goes to the log.
    `version` is the version R2 holds, whole or in part, or None when nothing was saved.
    `status` is the HTTP status the page gets.
    """

    message: str
    status: int = 422
    version: int | None = None


def sample_frames(count: int, samples: int = SAMPLES) -> list[int]:
    """`samples` frame indexes spread evenly from the first frame to the last, or every frame
    of a shorter video."""
    if count <= 0:
        raise ValueError("the video has no frames")
    return sorted({round(i) for i in np.linspace(0, count - 1, min(samples, count))})


def median_picture(video: Path, frames: pa.Table, indexes: Sequence[int]) -> np.ndarray:
    """The per-pixel median of the frames at `indexes`, as height x width x 3 RGB uint8.

    With an even count it takes the lower of the two middle values, so it stays uint8 and
    never needs a float copy of every frame.
    """
    from dinkdata.video.reader import VideoReader  # needs the cv extra

    with VideoReader(video, frames) as reader:
        stack = np.stack([reader[i].image for i in indexes])
    middle = (len(stack) - 1) // 2
    return np.partition(stack, middle, axis=0)[middle]


SETUPS: tuple[CameraSetup, ...] = get_args(CameraSetup)
FIT_SETUP_BEFORE_SUGGESTION: CameraSetup = "diagonal"
"""The setup a fit with none picked starts from, before its own pose suggests one."""


def diagram() -> dict[str, object]:
    """The court diagram the page draws and the order it asks for the clicks, in court feet.

    `order` is the steps: the floor keypoints, then each court line, then the three net tops.
    The page asks for LINE_POINTS_MIN to LINE_POINTS_MAX points along each line.
    """
    return {
        "order": [*FLOOR_KEYPOINTS, *COURT_LINES, *NET_TOPS],
        "line_points": {"min": LINE_POINTS_MIN, "max": LINE_POINTS_MAX},
        "points": [
            {"name": name, "court": list(KEYPOINTS[name][:2]), "net": name in NET_TOPS}
            for name in (*FLOOR_KEYPOINTS, *NET_TOPS)
        ],
        "lines": {name: [list(a), list(b)] for name, (a, b) in COURT_LINE_ENDS.items()},
        "setups": list(SETUPS),
    }


def to_clicks(
    clicks: Clicks,
    *,
    camera_id: str,
    video_id: str,
    version: int,
    frames: list[int],
    image_size: tuple[int, int],
    labeller: str,
    saved_at: dt.datetime | None = None,
) -> CameraClicks:
    """The `camera_clicks/v1` record for the page's clicks. Raises a pydantic
    `ValidationError` when a click is outside the image."""
    width, height = image_size
    return CameraClicks.model_validate(
        {
            "schema": "dinkdata.camera_clicks/v1",
            "camera_id": camera_id,
            "version": version,
            "video_id": video_id,
            "frames": frames,
            "single_frame": clicks.single_frame,
            "image_size": {"width": width, "height": height},
            "keypoints": clicks.keypoints,
            "line_points": clicks.line_points,
            "net_tops": clicks.net_tops,
            "overlay_rects": clicks.overlay_rects,
            "labeller": labeller,
            "saved_at": saved_at or dt.datetime.now(dt.UTC),
        }
    )


def fit(record: CameraClicks, setup: CameraSetup | None) -> CalibrationFit | Refusal:
    """Fit the clicks for `setup`, or for the suggested setup when it is None, or say why the
    solver refused them."""
    try:
        result = solve(record, setup=setup or FIT_SETUP_BEFORE_SUGGESTION)
        if setup is None:
            # The setup only names the camera and picks the warnings, so no refit is needed.
            suggested = suggest_setup(result.camera)
            result = dataclasses.replace(
                result,
                camera=result.camera.model_copy(update={"setup": suggested}),
                warnings=setup_warnings(record, suggested),
            )
        return result
    except CalibrationError as error:
        logger.warning("The solver refused the clicks for %s: %s", record.camera_id, error)
        for kind, message in REFUSALS.items():
            if isinstance(error, kind):
                return Refusal(message)
        raise


def view(result: CalibrationFit) -> dict[str, object]:
    """What the page shows for a fit: errors, the 3 worst keypoints and the fitted court."""
    camera = result.camera
    size = (camera.image_size.width, camera.image_size.height)
    held_back = result.held_back_px
    worst = sorted(held_back, key=lambda name: held_back[name], reverse=True)[:WORST]

    names: list[KeypointName] = [*FLOOR_KEYPOINTS, *NET_TOPS]
    centres = [[*line_centre(KEYPOINTS[n][:2]), KEYPOINTS[n][2]] for n in names]
    fitted = court_to_image(camera, np.array(centres), video_size=size)
    return {
        "setup": camera.setup,
        "suggested": suggest_setup(camera),
        "height_ft": height_ft(camera),
        "yaw_deg": yaw_deg(camera),
        "error_px": camera.reprojection_error_px,
        "held_back_px": held_back,
        "worst": worst,
        "warnings": result.warnings,
        "lines": {name: _polyline(points) for name, points in overlay_lines(result).items()},
        "net": _polyline(_net_top(result)),
        "fitted": dict(zip(names, _polyline(fitted), strict=True)),
    }


def overlay_lines(result: CalibrationFit) -> dict[CourtLine, np.ndarray]:
    """Each court line's painted centre in raw video pixels, (LINE_SAMPLES, 2) with NaN rows
    where the camera can't see it.

    People click the centre of a painted line, so the overlay draws centres, 1 in inside
    docs/COURT.md's boundaries. Drawing boundaries would make a good fit look about 3 px off
    near a low camera.
    """
    camera = result.camera
    size = (camera.image_size.width, camera.image_size.height)
    steps = np.linspace(0.0, 1.0, LINE_SAMPLES)[:, None]
    lines: dict[CourtLine, np.ndarray] = {}
    for name, (start, end) in COURT_LINE_ENDS.items():
        a, b = np.array(line_centre(start)), np.array(line_centre(end))
        lines[name] = court_to_image(camera, a + steps * (b - a), video_size=size)
    return lines


def _net_top(result: CalibrationFit) -> np.ndarray:
    """The top of the net at its rule-book heights, sideline to sideline."""
    camera = result.camera
    x = np.linspace(0.0, WIDTH, NET_SAMPLES)
    sideline = KEYPOINTS["net_top_left"][2]
    height = sideline + (NET_HEIGHT_CENTRE - sideline) * (1 - np.abs(x - CENTRE_X) / CENTRE_X)
    points = np.column_stack([x, np.full_like(x, NET_Y), height])
    return court_to_image(
        camera, points, video_size=(camera.image_size.width, camera.image_size.height)
    )


def _polyline(points: np.ndarray) -> list[list[float] | None]:
    """Pixels as JSON, with None where a point isn't visible."""
    return [[float(x), float(y)] if np.isfinite(x) and np.isfinite(y) else None for x, y in points]


# ---- saving ----


def local_versions(folder: Path) -> list[int]:
    """The `v<n>/` folders in a camera's local folder, oldest first."""
    if not folder.is_dir():
        return []
    found = [int(m.group(1)) for p in folder.iterdir() if (m := _VERSION.fullmatch(p.name))]
    return sorted(found)


def save(
    record: CameraClicks,
    result: CalibrationFit,
    *,
    cameras: Path,
    store: r2.ListingStore | None,
) -> int | Refusal:
    """Save `camera.json` and `clicks.json` as the camera's next version and return it.

    With a store, the version is claimed in R2 first, after any version in R2 or on this
    Mac, and a refused number moves on to the next. Then the same files go to
    `cameras/{camera_id}/v{n}/` locally, so the local folder never holds a version R2 refused.
    A failed save returns a `Refusal` that tells the person what was saved, and logs the cause:

    - R2 fails before the claim: nothing was saved, so save again.
    - A later file fails after the claim: v{n} is incomplete in R2. It has `clicks.json` but
      no `camera.json`, so nothing reads it, and the next save makes v{n + 1}.
    - The local write fails after the claim: R2 has v{n}, so copy it down, don't save again.
    - With R2 off, the local write fails: nothing was saved. R2 isn't mentioned.
    """
    camera_id = record.camera_id
    folder = cameras / camera_id
    tried = 0

    def files(n: int) -> dict[str, bytes]:
        nonlocal tried
        tried = n
        clicks = CameraClicks.model_validate({**record.model_dump(by_alias=True), "version": n})
        camera = CameraCalibration.model_validate(
            {**result.camera.model_dump(by_alias=True), "version": n}
        )
        # clicks.json first: it claims the version, and load_camera never reads a version
        # without camera.json, so a save that stops halfway is never read as a calibration.
        return {
            f"v{n}/clicks.json": to_json(clicks).encode(),
            f"v{n}/camera.json": to_json(camera).encode(),
        }

    after = max([0, *local_versions(folder)])
    if store is None:
        return _save_local(folder, after + 1, files)
    try:
        n = r2.put_new_version(store, f"{CAMERAS}/{camera_id}", files, after=after)
    except r2.IncompleteVersion as error:
        # `tried` is the number files() was last asked for, which is the claimed version.
        logger.warning("v%d of %s is incomplete in R2: %s", tried, camera_id, error)
        return Refusal(
            f"v{tried} is incomplete in R2: this save wrote its clicks.json but not its "
            f"camera.json, so nothing reads it as a calibration. {TERMINAL} "
            f"Save again, which makes v{tried + 1}.",
            status=502,
            version=tried,
        )
    except (r2.RcloneError, OSError) as error:
        logger.warning("R2 failed to save %s: %s", camera_id, error)
        return Refusal(f"R2 didn't answer. Nothing was saved. {TERMINAL} Save again.", status=502)
    target = folder / f"v{n}"
    try:
        _write_local(folder, n, files(n))
    except OSError as error:
        logger.warning("R2 has v%d of %s, but %s failed: %s", n, camera_id, target, error)
        return Refusal(
            f"R2 has v{n}, but this Mac couldn't write it to {target}. {TERMINAL} "
            "Don't save again. Fix the folder, then copy it down with "
            f"`uv run --env-file .env rclone copy r2:dinkdata/{CAMERAS}/{camera_id}/v{n} "
            f"{target} --immutable`.",
            status=502,
            version=n,
        )
    return n


def set_catalog_setup(
    store: r2.Store, camera_id: str, setup: CameraSetup, *, saved: int
) -> int | Refusal:
    """Set `setup` on every catalog row of the camera after version `saved` was saved, and
    return how many rows changed. A concurrent catalog write is retried, never lost. A
    failure is a `Refusal` that says v{saved} is saved, and the cause goes to the log."""
    try:
        return ingest.set_setup(store, camera_id, setup)
    except (r2.RcloneError, OSError, ValueError) as error:
        logger.warning("The catalog's setup for %s wasn't updated: %s", camera_id, error)
        return Refusal(
            f"v{saved} is saved, but the catalog's setup for {camera_id} wasn't updated. "
            f"{TERMINAL} Save again to retry, which makes v{saved + 1}.",
            status=502,
            version=saved,
        )


def _save_local(folder: Path, n: int, files: Callable[[int], dict[str, bytes]]) -> int | Refusal:
    """Save to the local folder only, as the next version not already there."""
    while True:
        try:
            _write_local(folder, n, files(n))
        except FileExistsError:
            n += 1
            continue
        except OSError as error:
            logger.warning("Writing %s failed: %s", folder / f"v{n}", error)
            return Refusal(
                f"This Mac couldn't write {folder / f'v{n}'}. {TERMINAL} "
                "Nothing was saved. Check the folder and save again.",
                status=500,
            )
        return n


def _write_local(folder: Path, n: int, files: dict[str, bytes]) -> None:
    """Write one version's files into a new `v<n>/` folder. Raises if the folder exists."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"v{n}").mkdir()
    for name, data in files.items():
        (folder / name).write_bytes(data)


# ---- where a calibration starts ----


class Start(StrictModel):
    """What the page starts with.

    A new calibration starts with the rectangles of the camera's latest version, from
    `rects_from`, and nothing else. `--from v<n>` starts with all of version n's clicks,
    rectangles, single frame and setup, and `from_version` is n. Either way a save is a new
    version. `video_id` and `image_size` are the saved version's, or None for an empty start.
    """

    from_version: int | None = None
    rects_from: int | None = None
    video_id: str | None = None
    image_size: tuple[int, int] | None = None
    clicks: Clicks = Field(default_factory=Clicks)


def parse_version(text: str) -> int | Refusal:
    """A version as `--from` takes it, `v3` or `3`."""
    match = re.fullmatch(r"v?([1-9][0-9]*)", text)
    if match is None:
        return Refusal("--from takes a saved version as v<n>, such as v2.")
    return int(match.group(1))


def starting_point(
    camera_id: str,
    *,
    cameras: Path,
    store: r2.ListingStore | None,
    from_version: int | None = None,
) -> Start | Refusal:
    """Where the page starts for `camera_id`: version `from_version`, or the latest
    version's rectangles.

    A version counts once it has both `clicks.json` and `camera.json`, on this Mac or in R2.
    This Mac's copy is read first, since versions never change. An unreadable latest version
    is logged and the one before it is used, so one bad file never blocks a new calibration.
    An unreadable `from_version` is a `Refusal`.
    """
    if not re.fullmatch(CAMERA_ID_PATTERN, camera_id):
        return Refusal("Camera ids look like c_ and 16 hex.")
    folder = cameras / camera_id
    try:
        saved = _saved_versions(folder, store, camera_id)
    except (r2.RcloneError, OSError) as error:
        logger.warning("R2 failed to list the versions of %s: %s", camera_id, error)
        return Refusal(f"R2 didn't answer, so the saved versions are unknown. {TERMINAL}")

    if from_version is not None:
        if from_version not in saved:
            listed = (
                f"Its saved versions are {', '.join(f'v{n}' for n in saved)}."
                if saved
                else "It has no saved version yet."
            )
            return Refusal(f"{camera_id} has no saved v{from_version}. {listed}")
        loaded = _read_version(folder, store, camera_id, from_version)
        if loaded is None:
            return Refusal(f"v{from_version} of {camera_id} couldn't be read. {TERMINAL}")
        record, camera = loaded
        clicks = Clicks(
            keypoints=record.keypoints,
            net_tops=record.net_tops,
            line_points=record.line_points,
            overlay_rects=record.overlay_rects,
            single_frame=record.single_frame,
            setup=camera.setup,
        )
        return _start(record, clicks, from_version=from_version)

    for n in reversed(saved):
        loaded = _read_version(folder, store, camera_id, n)
        if loaded is not None:
            record = loaded[0]
            return _start(record, Clicks(overlay_rects=record.overlay_rects), rects_from=n)
    return Start()


def _start(record: CameraClicks, clicks: Clicks, **versions: int) -> Start:
    size = (record.image_size.width, record.image_size.height)
    return Start(video_id=record.video_id, image_size=size, clicks=clicks, **versions)


def _saved_versions(folder: Path, store: r2.ListingStore | None, camera_id: str) -> list[int]:
    """Versions with both files, on this Mac or in R2, oldest first."""
    found = {
        n for n in local_versions(folder) if all((folder / f"v{n}" / f).is_file() for f in _FILES)
    }
    if store is not None:
        names = set(store.files(f"{CAMERAS}/{camera_id}"))
        for name in names:
            first, _, rest = name.partition("/")
            if (
                rest == _FILES[0]
                and (m := _VERSION.fullmatch(first))
                and all(f"{first}/{f}" in names for f in _FILES)
            ):
                found.add(int(m.group(1)))
    return sorted(found)


_FILES = ("clicks.json", "camera.json")


def _read_version(
    folder: Path, store: r2.ListingStore | None, camera_id: str, n: int
) -> tuple[CameraClicks, CameraCalibration] | None:
    """Version n's clicks and camera, checked against the contracts, or None after logging why
    not."""
    local = folder / f"v{n}"
    try:
        if all((local / f).is_file() for f in _FILES):
            texts = [(local / f).read_text() for f in _FILES]
        elif store is not None:
            with tempfile.TemporaryDirectory() as work:
                texts = []
                for f in _FILES:
                    path = Path(work) / f
                    store.get(f"{CAMERAS}/{camera_id}/v{n}/{f}", path)
                    texts.append(path.read_text())
        else:
            raise FileNotFoundError(local)
        record = CameraClicks.model_validate_json(texts[0])
        camera = CameraCalibration.model_validate_json(texts[1])
    except (ValidationError, r2.RcloneError, OSError) as error:
        logger.warning("v%d of %s couldn't be read: %s", n, camera_id, error)
        return None
    if (record.camera_id, record.version, camera.camera_id, camera.version) != (
        camera_id,
        n,
        camera_id,
        n,
    ):
        logger.warning("v%d of %s holds another camera or version", n, camera_id)
        return None
    return record, camera


# ---- picking the video ----


def pick_video(rows: Sequence[CatalogRow], camera_id: str, video_id: str | None = None) -> str:
    """The camera's first video in the catalog, or `video_id` after checking it is the
    camera's. Raises `ValueError` with what to do."""
    videos = [row.video_id for row in rows if row.camera_id == camera_id]
    if not videos:
        raise ValueError(
            f"the catalog has no video of camera {camera_id}. Ingest one with `dink ingest`."
        )
    if video_id is None:
        return videos[0]
    if video_id not in videos:
        raise ValueError(
            f"{video_id} isn't a video of camera {camera_id} in the catalog. Its videos are "
            f"{', '.join(videos)}."
        )
    return video_id
