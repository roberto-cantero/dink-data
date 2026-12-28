"""The labelled clips the trained ball tracker learns from (DESIGN 6.5 step 5).

A clip is a run of consecutive labelled frames, cropped as the ball stage crops them, with the
empty court of its 2-minute window. Only videos in the train split are read. The split comes
from the catalog and again from the label file, and training stops if they disagree.

A frame is used when a person judged it: the ball was clicked, or it can't be seen. A position
CVAT filled in between two clicks can be off, so the network sees that frame but isn't scored on
it. `dink eval` leaves those frames out of the gate rows for the same reason.
"""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa

from dinkdata.ball.background import empty_court
from dinkdata.ball.crop import court_crop
from dinkdata.ball.view import BallView, ball_view
from dinkdata.contracts.ball import BALL_LABELS
from dinkdata.contracts.catalog import CATALOG
from dinkdata.contracts.frames import FRAMES
from dinkdata.contracts.tables import column
from dinkdata.court.calibration import camera_for_video
from dinkdata.data.folder import FolderStore
from dinkdata.data.r2 import versions
from dinkdata.video.reader import TOLERANCE, VideoReader

LABELS = "labels/ball"
OWNER = "robby"
"""Whose clicks count when two people labelled one video, as in `dink eval`."""
READERS = 3
"""Clips decoded at once. Each holds up to 120 full frames for its empty court, about 1.5 GB."""
RADIUS_SHARE = 10 / 1080
"""The radius of the ball gate (docs/EVAL.md), as a share of the video's height."""


class ClipError(ValueError):
    """The training clips can't be used."""


@dataclass(frozen=True)
class LabelFile:
    video_id: str
    path: str
    """Its path in the bucket."""


@dataclass(frozen=True)
class Clip:
    """Consecutive labelled frames of one video, in crop pixels."""

    video_id: str
    pictures: np.ndarray
    """Frames x height x width x 3, uint8 RGB."""
    background: np.ndarray
    xy: np.ndarray
    """Frames x 2. NaN where the crop doesn't show a ball."""
    judged: np.ndarray
    """Frames, bool. A frame a person judged."""
    masked: np.ndarray
    """Frames, bool. A person saw the ball where the crop is black, so no tracker with this crop
    can find it."""
    mask: np.ndarray
    """`CourtCrop.mask`."""
    radius: np.ndarray
    """The gate's radius in crop pixels, across and down."""

    def __len__(self) -> int:
        return len(self.pictures)


def video_splits(folder: Path) -> dict[str, str]:
    """The split of each video in the catalog of `folder`."""
    catalog = folder / "catalog" / "catalog.parquet"
    if not catalog.exists():
        raise ClipError(f"{catalog} is missing. Copy it from R2 as docs/DATA.md says")
    return {row.video_id: row.split for row in CATALOG.rows(CATALOG.read(catalog))}


def labellers(store: FolderStore, kind: str) -> dict[str, set[str]]:
    """Who labelled each video, from the paths `{kind}/{video_id}/{labeller}/{file}`."""
    found: dict[str, set[str]] = {}
    for name in store.files(kind):
        video_id, _, rest = name.partition("/")
        if rest.count("/") == 1:
            found.setdefault(video_id, set()).add(rest.partition("/")[0])
    return found


def latest_labels(
    store: FolderStore, kind: str, video_id: str, handles: set[str], suffix: str
) -> str:
    """The path of the latest version by OWNER, or else by the first of `handles`."""
    handle = OWNER if OWNER in handles else min(handles)
    version = max(versions(store, f"{kind}/{video_id}/{handle}"))
    return f"{kind}/{video_id}/{handle}/v{version}.{suffix}"


def train_labels(folder: Path, only: Sequence[str] = ()) -> list[LabelFile]:
    """The latest ball labels of each train video in `folder`, or of the videos in `only`."""
    store = FolderStore(folder)
    split = video_splits(folder)
    handles = labellers(store, LABELS)
    for video_id in only:
        if video_id not in handles:
            raise ClipError(f"{video_id} has no ball labels in {folder}/{LABELS}")
        if split.get(video_id) != "train":
            raise ClipError(
                f"{video_id} is in the {split.get(video_id)} split. Training reads only train"
            )
    found = []
    for video_id in sorted(only or (v for v in handles if split.get(v) == "train")):
        path = latest_labels(store, LABELS, video_id, handles[video_id], "parquet")
        found.append(LabelFile(video_id, path))
    if not found:
        raise ClipError(f"{folder}/{LABELS} has no labels of a train video")
    return found


def half_labels(folder: Path, files: Sequence[LabelFile], seed: int) -> list[LabelFile]:
    """Half of the clips of `files`, with half of each camera setup's clips, for `dink ball train
    --half`. A video's clips stay together, and the same seed always picks the same videos."""
    catalog = CATALOG.read(folder / "catalog" / "catalog.parquet")
    setup_of = {row.video_id: row.setup for row in CATALOG.rows(catalog)}
    for file in files:
        if setup_of[file.video_id] is None:
            raise ClipError(
                f"{file.video_id} has no camera setup in the catalog, so it can't be split"
            )
    clips = {file: len(_clip_rows(BALL_LABELS.read(folder / file.path))) for file in files}
    rng = np.random.default_rng(seed)
    half: list[LabelFile] = []
    seen = taken = 0
    for setup in sorted({str(setup_of[file.video_id]) for file in files}):
        group = sorted(
            (f for f in files if setup_of[f.video_id] == setup), key=lambda f: f.video_id
        )
        seen += sum(clips[file] for file in group)
        for pick in rng.permutation(len(group)):
            # Counting over all setups so far keeps an odd clip in each from adding up.
            if taken + clips[group[pick]] <= seen // 2:
                half.append(group[pick])
                taken += clips[group[pick]]
    if not half:
        raise ClipError(f"half of the clips of {len(files)} videos is none")
    return sorted(half, key=lambda file: file.video_id)


def load_clips(
    folder: Path,
    videos: Path,
    labels: Sequence[LabelFile],
    *,
    frames: int,
    height: int,
    width: int,
    log: Callable[[str], None] = print,
) -> list[Clip]:
    """Every clip of `labels` with at least `frames` frames, cropped to `height` x `width`."""

    def load(file: LabelFile) -> list[Clip]:
        return _video_clips(folder, videos, file, height, width)

    found: list[Clip] = []
    with ThreadPoolExecutor(READERS) as pool:
        for done, clips in enumerate(pool.map(load, labels), 1):
            found += clips
            if done % 10 == 0 or done == len(labels):
                log(f"read the clips of {done} of {len(labels)} videos")
    clips = [c for c in found if len(c) >= frames]
    if not clips:
        raise ClipError(f"no clip has {frames} labelled frames in a row")
    total = sum(len(c) for c in clips)
    judged = sum(int(c.judged.sum()) for c in clips)
    balls = sum(int((c.judged & ~np.isnan(c.xy[:, 0])).sum()) for c in clips)
    log(
        f"{len(clips)} clips of {len({c.video_id for c in clips})} train videos: {total} frames, "
        f"{judged} judged by a person, {balls} of them with a ball. "
        f"{sum(int(c.masked.sum()) for c in clips)} more balls are where the crop is black. "
        f"{len(found) - len(clips)} shorter clips left out"
    )
    return clips


def _video_clips(
    folder: Path, videos: Path, file: LabelFile, height: int, width: int
) -> list[Clip]:
    rows = BALL_LABELS.read(folder / file.path)
    if set(rows.column("split").to_pylist()) - {"train"}:
        raise ClipError(f"{file.path} has labels of another split. Training reads only train")
    video, times = video_times(videos, file.video_id)
    _check_times(file, rows, times)
    camera = camera_for_video(FolderStore(folder), file.video_id)
    index, visible = column(rows, "frame"), column(rows, "visible")
    judged = ~visible | column(rows, "clicked")
    xy = np.column_stack([column(rows, "x"), column(rows, "y")]).astype(float)
    clips = []
    for part in _clip_rows(rows):
        middle = float(column(rows, "t")[part[len(part) // 2]])
        empty = empty_court(video, times, middle)
        clips.append(
            cut_clip(
                file.video_id,
                (video, times),
                slice(int(index[part[0]]), int(index[part[-1]]) + 1),
                xy[part],
                judged[part],
                empty,
                ball_view(camera, (empty.shape[1], empty.shape[0])),
                (width, height),
            )
        )
    return clips


def video_times(videos: Path, video_id: str) -> tuple[Path, pa.Table]:
    """The video's file and its frame times."""
    video, times = videos / f"{video_id}.mp4", videos / f"{video_id}.frames.parquet"
    for path in (video, times):
        if not path.exists():
            raise ClipError(f"{path} is missing. Copy it from R2 as docs/DATA.md says")
    return video, FRAMES.read(times)


def cut_clip(
    video_id: str,
    source: tuple[Path, pa.Table],
    frames: slice,
    xy: np.ndarray,
    judged: np.ndarray,
    empty: np.ndarray,
    view: BallView,
    size: tuple[int, int],
) -> Clip:
    """The clip of `frames`, cropped to `size`, width and height. `source` is what `video_times`
    gives. `xy` is each frame's ball in the video's pixels, NaN where there is none, and `empty`
    is the empty court."""
    crop = court_crop(view, *size)
    with VideoReader(*source) as reader:
        read = reader.iter_frames(frames.start, frames.stop)
        pictures = np.stack([crop.picture(frame.image) for frame in read])
    places = crop.to_crop(xy)
    shown = crop.shows(places)
    places[~shown] = np.nan
    return Clip(
        video_id=video_id,
        pictures=pictures,
        background=crop.picture(empty),
        xy=places,
        judged=judged.copy(),
        masked=~np.isnan(xy[:, 0]) & ~shown,
        mask=crop.mask,
        radius=RADIUS_SHARE * empty.shape[0] * crop.scale,
    )


def _clip_rows(rows: pa.Table) -> list[np.ndarray]:
    """The row numbers of each clip, a run of consecutive frames."""
    index = column(rows, "frame")
    return np.split(np.arange(len(index)), np.flatnonzero(np.diff(index) != 1) + 1)


def _check_times(file: LabelFile, rows: pa.Table, times: pa.Table) -> None:
    """Labels made from another copy of the video would teach the wrong frames (ADR 0001)."""
    t, index = column(times, "t"), column(rows, "frame")
    if index[-1] >= len(t) or np.abs(t[index] - column(rows, "t")).max() > TOLERANCE:
        raise ClipError(f"{file.path} doesn't match the times of the video's frames")
