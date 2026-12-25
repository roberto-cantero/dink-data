"""Clips cut from the rules tracker's sure rows, for `dink ball train --sure-rows` (#203).

A tracker can learn first from many games that nobody labelled, and then from the clicked clips
(`--start-from`). The rows come from a run of the rules tracker on train games. A row is sure by
the rule of `REAL_DETECTION_CONF`, and about 1 in 10 sure rows is wrong. The network sees every
frame of a clip but is only scored on the sure ones, because the rules tracker often misses a ball
that is there. So these clips never teach what a frame with no ball looks like.
"""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from dinkdata.ball import REAL_DETECTION_CONF
from dinkdata.ball.background import background_at, read_backgrounds
from dinkdata.ball.clips import READERS, Clip, ClipError, LabelFile, cut_clip, video_times
from dinkdata.ball.view import ball_view
from dinkdata.contracts.ball import BALL
from dinkdata.contracts.catalog import CATALOG
from dinkdata.contracts.tables import column
from dinkdata.court.calibration import camera_for_video
from dinkdata.data.folder import FolderStore
from dinkdata.video.reader import TOLERANCE

CLIP_FRAMES = 16
"""Short, so that the memory for a clip of 2 s holds 4 moments of play instead of 1."""
SURE_SHARE = 0.5
"""The least share of a clip's frames that must be sure."""


def sure_files(folder: Path, run_id: str) -> list[LabelFile]:
    """The ball.parquet of each game in `runs/{run_id}`. Every game must be a train game, tracked
    by the rules tracker."""
    split = {
        row.video_id: row.split
        for row in CATALOG.rows(CATALOG.read(folder / "catalog" / "catalog.parquet"))
    }
    found = []
    for path in sorted((folder / "runs" / run_id).glob("*/ball.parquet")):
        video_id = path.parent.name
        if split.get(video_id) != "train":
            raise ClipError(
                f"{video_id} is in the {split.get(video_id)} split. Training reads only train"
            )
        tracker = path.with_name("ball_tracker.txt")
        if not tracker.exists() or tracker.read_text().strip() != "rules":
            raise ClipError(f"{video_id} in runs/{run_id} wasn't tracked by the rules tracker")
        found.append(LabelFile(video_id, path.relative_to(folder).as_posix()))
    if not found:
        raise ClipError(f"{folder}/runs/{run_id} has no ball.parquet")
    return found


def sure_clips(
    folder: Path,
    videos: Path,
    files: Sequence[LabelFile],
    *,
    per_video: int,
    seed: int,
    height: int,
    width: int,
    log: Callable[[str], None] = print,
) -> list[Clip]:
    """Up to `per_video` clips of each game in `files`, picked at random among those with enough
    sure rows. The same seed always picks the same ones."""

    def load(file: LabelFile) -> list[Clip]:
        return _video_clips(folder, videos, file, per_video, seed, height, width)

    clips: list[Clip] = []
    with ThreadPoolExecutor(READERS) as pool:
        for done, found in enumerate(pool.map(load, files), 1):
            clips += found
            if done % 10 == 0 or done == len(files):
                log(f"read the sure clips of {done} of {len(files)} videos")
    if not clips:
        raise ClipError(f"no {CLIP_FRAMES} frames in a row have enough sure rows")
    log(
        f"{len(clips)} clips of {len({c.video_id for c in clips})} train videos: "
        f"{sum(len(c) for c in clips)} frames, {sum(int(c.judged.sum()) for c in clips)} with a "
        "sure ball"
    )
    return clips


def _video_clips(
    folder: Path,
    videos: Path,
    file: LabelFile,
    per_video: int,
    seed: int,
    height: int,
    width: int,
) -> list[Clip]:
    video, times = video_times(videos, file.video_id)
    rows = BALL.read(folder / file.path)
    t = column(rows, "t")
    if len(t) != len(times) or np.abs(t - column(times, "t")).max() > TOLERANCE:
        raise ClipError(f"{file.path} doesn't match the times of the video's frames")
    sure = (
        column(rows, "visible")
        & ~column(rows, "interpolated")
        & (column(rows, "conf") >= REAL_DETECTION_CONF)
    )
    xy = np.column_stack([column(rows, "x"), column(rows, "y")]).astype(float)
    count = len(sure) // CLIP_FRAMES
    share = sure[: count * CLIP_FRAMES].reshape(count, CLIP_FRAMES).mean(axis=1)
    good = np.flatnonzero(share >= SURE_SHARE)
    rng = np.random.default_rng([seed, int(file.video_id.removeprefix("v_"), 16)])
    picked = np.sort(rng.permutation(good)[:per_video])
    windows = read_backgrounds((folder / file.path).parent / "backgrounds")
    camera = camera_for_video(FolderStore(folder), file.video_id)
    clips = []
    for start in picked * CLIP_FRAMES:
        part = slice(int(start), int(start) + CLIP_FRAMES)
        empty = background_at(windows, float(t[part][CLIP_FRAMES // 2])).image()
        clip = cut_clip(
            file.video_id,
            (video, times),
            part,
            np.where(sure[part, None], xy[part], np.nan),
            sure[part],
            empty,
            ball_view(camera, (empty.shape[1], empty.shape[0])),
            (width, height),
        )
        clip.judged[clip.masked] = False  # the crop doesn't show this ball
        clips.append(clip)
    return clips
