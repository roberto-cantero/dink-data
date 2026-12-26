"""Training the event spotter's trees on silver labels (DESIGN 6.7 step 4): `dink events train`.

It reads the latest silver game log of each game in `labels/silver-events/` and the game's
ball.parquet in one run. Only train games are read. A game of another split stops the training
before its labels are opened, because dev, test and gold measure and never train.

Labellers mark a rally from its start to its end and nothing outside it, so only those frames
teach. A frame outside is unknown, not "nothing". So is a frame within `NEAR_FRAMES` of an event,
because a label can be that far off and eval still counts it. Rallies nobody has reviewed are left
out.

`models/spotter/{version}/` gets `model.pkl` and `training.json`, which records the settings, the
seed, each game's label file, camera and ball tracker, the inputs, the commit and the scikit-learn
version. The same labels, settings and seed give the same model.
"""

import json
import pickle
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field

from dinkdata.ball.clips import OWNER, video_splits
from dinkdata.contracts.ball import BALL
from dinkdata.contracts.common import RunId, StrictModel, load
from dinkdata.contracts.game_log import EventLog, Rally
from dinkdata.contracts.tables import column
from dinkdata.court.calibration import camera_for_video
from dinkdata.data.folder import FolderStore
from dinkdata.data.r2 import versions
from dinkdata.events.inputs import INPUT_NAMES, frame_inputs
from dinkdata.events.spot import MERGE_FRAMES
from dinkdata.events.trained import (
    KINDS,
    MODEL_FILE,
    MODELS,
    RECORD_FILE,
    sklearn_version,
)
from dinkdata.events.view import CourtView
from dinkdata.run.commit import git_commit
from dinkdata.video.reader import TOLERANCE

LABELS = "labels/silver-events"
NEAR_FRAMES = MERGE_FRAMES
"""Frames on each side of an event that count neither as the event nor as "nothing"."""
UNKNOWN = -1


class SpotterConfig(StrictModel):
    """The settings of a training run, saved in training.json. #283 picks better ones."""

    run: RunId = Field(description="The run whose ball.parquet files the spotter learns from.")
    seed: int = Field(default=0, ge=0)
    rounds: int = Field(default=150, gt=0, description="Boosting rounds, one tree a kind each.")
    learning_rate: float = Field(default=0.1, gt=0)
    leaves: int = Field(default=15, ge=2, description="The most leaves of a tree.")
    leaf_frames: int = Field(default=10, gt=0, description="The fewest frames in a leaf.")
    l2: float = Field(default=1.0, ge=0, description="Pulls the value of a small leaf to 0.")
    input_share: float = Field(
        default=0.5, gt=0, le=1, description="The share of the inputs each split picks from."
    )


class SpotterTrainError(ValueError):
    """Training can't start."""


@dataclass(frozen=True)
class SilverFile:
    video_id: str
    path: str
    """Its path in the bucket."""


def silver_files(folder: Path) -> list[SilverFile]:
    """The latest silver labels of each game in `folder`, which must all be train games."""
    store = FolderStore(folder)
    split = video_splits(folder)
    labellers: dict[str, set[str]] = {}
    for name in store.files(LABELS):
        video_id, _, rest = name.partition("/")
        if rest.count("/") == 1:
            labellers.setdefault(video_id, set()).add(rest.partition("/")[0])
    found = []
    for video_id, handles in sorted(labellers.items()):
        if split.get(video_id) != "train":
            where = f"in the {split[video_id]} split" if video_id in split else "not in the catalog"
            raise SpotterTrainError(f"{video_id} is {where}. Training reads only train")
        handle = OWNER if OWNER in handles else min(handles)
        latest = max(versions(store, f"{LABELS}/{video_id}/{handle}"), default=None)
        if latest is not None:
            path = f"{LABELS}/{video_id}/{handle}/v{latest}.json"
            found.append(SilverFile(video_id, path))
    if not found:
        raise SpotterTrainError(f"{folder}/{LABELS} has no labels")
    return found


def train(
    folder: Path,
    version: str,
    config: SpotterConfig,
    *,
    log: Callable[[str], None] = print,
) -> Path:
    """Train version `version` on the silver labels in `folder`. Returns its `model.pkl`."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    out = folder / MODELS / version
    if (out / MODEL_FILE).exists():
        raise SpotterTrainError(
            f"{out / MODEL_FILE} exists, and a finished version is never replaced"
        )
    games, values, kinds = [], [], []
    for file in silver_files(folder):
        game, x, y = _examples(folder, file, config.run)
        log(f"{file.video_id}: {game['rallies']} rallies, {_counts(y)}")
        games.append(game)
        values.append(x)
        kinds.append(y)
    x, y = np.concatenate(values), np.concatenate(kinds)
    if len(np.unique(y)) < 2:
        raise SpotterTrainError("the labels need reviewed rallies with events in them")
    trees = HistGradientBoostingClassifier(
        max_iter=config.rounds,
        learning_rate=config.learning_rate,
        max_leaf_nodes=config.leaves,
        min_samples_leaf=config.leaf_frames,
        l2_regularization=config.l2,
        max_features=config.input_share,
        early_stopping=False,  # pyright: ignore[reportArgumentType]
        random_state=config.seed,
    )
    with threadpool_limits(
        1
    ):  # the file holds the number of threads, so another gives another file
        trees.fit(x, y)
    record: dict[str, Any] = {
        "config": config.model_dump(),
        "games": games,
        "frames": {kind: int((y == k).sum()) for k, kind in enumerate(KINDS)},
        "inputs": list(INPUT_NAMES),
        "commit": git_commit(),
        "scikit_learn": sklearn_version(),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / RECORD_FILE).write_text(json.dumps(record, indent=2) + "\n")
    # Last, because a version counts as finished once it has a model.
    (out / MODEL_FILE).write_bytes(pickle.dumps(trees, protocol=5))
    log(f"trained on {len(games)} games, {_counts(y)}")
    log(f"wrote {out / MODEL_FILE}")
    return out / MODEL_FILE


def _examples(
    folder: Path, file: SilverFile, run_id: str
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """What training.json says of the game, and the inputs and kind of each frame that teaches."""
    silver = load(EventLog, folder / file.path)
    if silver.video_id != file.video_id:
        raise SpotterTrainError(f"{file.path} is for {silver.video_id}")
    camera = camera_for_video(FolderStore(folder), file.video_id)
    if camera is None:
        raise SpotterTrainError(f"the camera of {file.video_id} has no calibration in {folder}")
    run = folder / "runs" / run_id / file.video_id
    if not (run / "ball.parquet").exists():
        raise SpotterTrainError(
            f"{run / 'ball.parquet'} is missing. Copy the run from R2 as docs/OPERATIONS.md says"
        )
    ball = BALL.read(run / "ball.parquet")
    frames, times = column(ball, "frame"), column(ball, "t")
    rallies = [r for g in silver.games for r in g.rallies if r.reviewed]
    kinds = np.full(len(frames), UNKNOWN)
    for rally in rallies:
        _check_times(file, rally, frames, times)
        _mark(kinds, frames, rally)
    teaches = kinds != UNKNOWN
    view = CourtView(camera, (camera.image_size.width, camera.image_size.height))
    tracker = run / "ball_tracker.txt"
    game = {
        "video_id": file.video_id,
        "labels": file.path,
        "camera": f"{camera.camera_id} v{camera.version}",
        "ball_tracker": tracker.read_text().strip() if tracker.exists() else None,
        "rallies": len(rallies),
    }
    return game, frame_inputs(ball, view).values[teaches], kinds[teaches]


def _mark(kinds: np.ndarray, frames: np.ndarray, rally: Rally) -> None:
    """Set the kind of each frame of `rally` that teaches."""
    kinds[(frames >= rally.start_frame) & (frames <= rally.end_frame)] = KINDS.index("nothing")
    for event in rally.events:
        kinds[np.abs(frames - event.frame) <= NEAR_FRAMES] = UNKNOWN
    # Two events can share a frame. The one that comes first in KINDS is kept.
    for event in sorted(rally.events, key=lambda e: -KINDS.index(e.type)):
        kinds[frames == event.frame] = KINDS.index(event.type)


def _check_times(file: SilverFile, rally: Rally, frames: np.ndarray, times: np.ndarray) -> None:
    """Labels made from another copy of the video would teach the wrong frames (ADR 0001)."""
    marks = [(rally.start_frame, rally.start_t), (rally.end_frame, rally.end_t)]
    marks += [(e.frame, e.t) for e in rally.events]
    marked, t = (np.array(part) for part in zip(*marks, strict=True))
    rows = np.searchsorted(frames, marked)
    if rows.max() >= len(frames) or np.any(
        (frames[rows] != marked) | (np.abs(times[rows] - t) > TOLERANCE)
    ):
        raise SpotterTrainError(
            f"{rally.id} of {file.path} doesn't match the times of the game's ball.parquet"
        )


def _counts(y: np.ndarray) -> str:
    hits, bounces, nets = (int((y == k).sum()) for k in range(1, len(KINDS)))
    return f"{len(y)} frames with {hits} hits, {bounces} bounces and {nets} net touches"
