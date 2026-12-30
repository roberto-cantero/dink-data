"""Training the event spotter's trees on silver labels (DESIGN 6.7 step 4): `dink events train`.

It reads the latest silver game log of each game in `labels/silver-events/`, and the game's
ball.parquet and players.parquet in one run. The run's player names are matched to the labels' at
each hit, because a tracker can trade two partners' ids during a game (`dinkdata.events.names`).
Only train games are read. A game of another split stops the training before its labels are opened,
because dev, test and gold measure and never train.

Labellers mark a rally from its serve to its end and nothing outside it. So the frames of a rally
teach, and the `BEFORE_SERVE` frames before its serve teach "nothing": a run's rally can start
early, and a server holding the ball looks much like one hitting it (K21). Any other frame outside
is unknown, not "nothing". So is a frame within `NEAR_FRAMES` of an event, because a label can be
that far off and eval still counts it. Rallies nobody has reviewed are left out.

`models/spotter/{version}/` gets `model.pkl` and `training.json`, which records the settings, the
seed, each game's label file, camera, ball tracker and matched hits, the inputs, the commit and
the scikit-learn version. The same labels, run files, settings and seed give the same model.
"""

import json
import pickle
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
from pydantic import Field

from dinkdata.ball.clips import LabelFile, labellers, latest_labels, video_splits
from dinkdata.contracts.ball import BALL
from dinkdata.contracts.common import RunId, StrictModel, load
from dinkdata.contracts.events import Hit
from dinkdata.contracts.game_log import EventLog, Rally
from dinkdata.contracts.players import read_players
from dinkdata.contracts.tables import column
from dinkdata.court.calibration import camera_for_video
from dinkdata.data.folder import FolderStore
from dinkdata.eval.events import MAX_GAP_FRAMES
from dinkdata.events.inputs import (
    HITTER_NAMES,
    INPUT_NAMES,
    REACH,
    FrameInputs,
    Group,
    frame_inputs,
    hitter_names,
    input_names,
)
from dinkdata.events.names import LabelledHit, Names, match_names
from dinkdata.events.trained import (
    KINDS,
    MODEL_FILE,
    MODELS,
    RECORD_FILE,
    Span,
    TrainedSpotter,
    seen_players,
    sklearn_version,
)
from dinkdata.events.view import CourtView
from dinkdata.events.wrists import PLAYER_IDS, Wrists
from dinkdata.players.stage import BALL_FILE, PLAYERS_FILE
from dinkdata.run.commit import git_commit
from dinkdata.video.reader import TOLERANCE

if TYPE_CHECKING:
    from sklearn.ensemble import HistGradientBoostingClassifier

LABELS = "labels/silver-events"
NEAR_FRAMES = MAX_GAP_FRAMES
"""Frames on each side of an event that count neither as the event nor as "nothing", the gap eval
allows."""
BEFORE_SERVE = REACH
"""Frames before a labelled serve that count as "nothing", as many as the inputs of the serve look
back. The bounce of a drop serve can be among them. It isn't an event of the rally, so finding it
would be wrong too."""
UNKNOWN = -1
CHOSEN: tuple[Group, ...] = ("motion", "court", "players")
"""The groups a spotter learns from unless told otherwise. On the 10 silver games `track` and `conf`
added nothing beyond noise to any score, and the others did (#283)."""


class SpotterConfig(StrictModel):
    """The settings of a training run, saved in training.json. The defaults were picked on the 10
    silver games of #283, with each camera left out in turn. Dev picked nothing."""

    run: RunId = Field(description="The run whose ball and players the spotter learns from.")
    inputs: list[Group] = Field(
        default_factory=lambda: list(CHOSEN),
        min_length=1,
        description="The groups of inputs to learn from. Without players it names no hitter.",
    )
    seed: int = Field(default=0, ge=0)
    rounds: int = Field(default=300, gt=0, description="Boosting rounds, one tree a kind each.")
    learning_rate: float = Field(default=0.05, gt=0)
    leaves: int = Field(default=15, ge=2, description="The most leaves of a tree.")
    leaf_frames: int = Field(default=10, gt=0, description="The fewest frames in a leaf.")
    l2: float = Field(default=1.0, ge=0, description="Pulls the value of a small leaf to 0.")
    input_share: float = Field(
        default=0.5, gt=0, le=1, description="The share of the inputs each split picks from."
    )


class SpotterTrainError(ValueError):
    """Training can't start."""


def silver_files(folder: Path) -> list[LabelFile]:
    """The latest silver labels of each game in `folder`, which must all be train games."""
    store = FolderStore(folder)
    split = video_splits(folder)
    found = []
    for video_id, handles in sorted(labellers(store, LABELS).items()):
        if split.get(video_id) != "train":
            where = f"in the {split[video_id]} split" if video_id in split else "not in the catalog"
            raise SpotterTrainError(f"{video_id} is {where}. Training reads only train")
        found.append(LabelFile(video_id, latest_labels(store, LABELS, video_id, handles, "json")))
    if not found:
        raise SpotterTrainError(f"{folder}/{LABELS} has no labels")
    return found


@dataclass(frozen=True)
class SilverGame:
    """A game's silver labels beside what a run saw of it."""

    record: dict[str, Any]
    """What training.json says of the game."""
    camera_id: str
    ball: pa.Table
    inputs: FrameInputs
    kinds: np.ndarray
    """The kind of each row of `ball`, or UNKNOWN where nothing is taught."""
    hitters: np.ndarray
    """The run's player who hits the ball at each row, as a place in PLAYER_IDS, or UNKNOWN. The
    rows within NEAR_FRAMES of a hit count too, because a candidate can be that far off."""
    rallies: list[tuple[Rally, Names | None]]
    """The reviewed rallies, with the matched names of their game. None without the players."""
    names: list[Names]
    """The matched names of each game of the labels."""

    @property
    def spans(self) -> list[Span]:
        """The frames of each rally that the labels can judge: those that teach, and those where
        eval still pairs its first or last event."""
        return [
            (min(_first_taught(r), r.start_frame - NEAR_FRAMES), r.end_frame + NEAR_FRAMES)
            for r, _ in self.rallies
        ]


def read_games(
    folder: Path, run_id: str, *, players: bool, log: Callable[[str], None] = print
) -> list[SilverGame]:
    """Every game with silver labels in `folder`. Without `players` it reads only the ball."""
    games = []
    for file in silver_files(folder):
        game = _read_game(folder, file, run_id, players=players)
        log(f"{file.video_id}: {_summary(game)}")
        games.append(game)
    return games


def without_each_camera(
    games: Sequence[SilverGame],
) -> list[tuple[str, list[SilverGame], list[SilverGame]]]:
    """Each camera, its games, and the games of all other cameras, which may teach a spotter that
    judges the first ones."""
    cameras = sorted({game.camera_id for game in games})
    if len(cameras) < 2:
        raise SpotterTrainError("leaving a camera out needs games from at least 2 cameras")
    return [
        (
            camera,
            [game for game in games if game.camera_id == camera],
            [game for game in games if game.camera_id != camera],
        )
        for camera in cameras
    ]


def fit(games: Sequence[SilverGame], config: SpotterConfig) -> TrainedSpotter:
    """Train on `games`. The same games, settings and seed give the same spotter."""
    names = input_names(config.inputs)
    used = [INPUT_NAMES.index(name) for name in names]
    rows = [game.kinds != UNKNOWN for game in games]
    x = np.concatenate([g.inputs.values[r][:, used] for g, r in zip(games, rows, strict=True)])
    y = np.concatenate([g.kinds[r] for g, r in zip(games, rows, strict=True)])
    if len(np.unique(y)) < 2:
        raise SpotterTrainError("the labels need reviewed rallies with events in them")
    hitter = None
    about_player = hitter_names(config.inputs)
    if about_player:
        hits = [game.hitters != UNKNOWN for game in games]
        each = np.concatenate([g.inputs.hitter[r] for g, r in zip(games, hits, strict=True)])
        who = np.concatenate([g.hitters[r] for g, r in zip(games, hits, strict=True)])
        if not len(who):
            raise SpotterTrainError(
                "no hit has a player matched to one of the run's. Check the names in the run's "
                "players.parquet"
            )
        is_hitter = who[:, None] == np.arange(len(PLAYER_IDS))
        seen = seen_players(each)
        read = [HITTER_NAMES.index(name) for name in about_player]
        hitter = _fit_trees(each[seen][:, read], is_hitter[seen], config)
    return TrainedSpotter(names, about_player, _fit_trees(x, y, config), hitter)


def _fit_trees(
    x: np.ndarray, y: np.ndarray, config: SpotterConfig
) -> "HistGradientBoostingClassifier":
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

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
    # The file holds the number of threads, so another number gives another file.
    with threadpool_limits(1):
        trees.fit(x, y)
    return trees


def train(
    folder: Path,
    version: str,
    config: SpotterConfig,
    *,
    log: Callable[[str], None] = print,
) -> Path:
    """Train version `version` on the silver labels in `folder`. Returns its `model.pkl`."""
    out = folder / MODELS / version
    if (out / MODEL_FILE).exists():
        raise SpotterTrainError(
            f"{out / MODEL_FILE} exists, and a finished version is never replaced"
        )
    games = read_games(folder, config.run, players="players" in config.inputs, log=log)
    spotter = fit(games, config)
    record = training_record(games, spotter, config, git_commit())
    out.mkdir(parents=True, exist_ok=True)
    (out / RECORD_FILE).write_text(json.dumps(record, indent=2) + "\n")
    # Last and in one step, because a version counts as finished once it has a model.
    part = out / f"{MODEL_FILE}.part"
    models = {"kinds": spotter.kinds, "hitter": spotter.hitter}
    part.write_bytes(pickle.dumps(models, protocol=5))
    part.replace(out / MODEL_FILE)
    taught = np.concatenate([game.kinds for game in games])
    log(f"trained on {len(games)} games, {_counts(taught)}")
    log(f"wrote {out / MODEL_FILE}")
    return out / MODEL_FILE


def training_record(
    games: Sequence[SilverGame], spotter: TrainedSpotter, config: SpotterConfig, commit: str
) -> dict[str, Any]:
    """What training.json says of a spotter that `fit` trained on `games`."""
    kinds = np.concatenate([game.kinds for game in games])
    return {
        "config": config.model_dump(),
        "games": [game.record for game in games],
        "frames": {kind: int((kinds == k).sum()) for k, kind in enumerate(KINDS)},
        "inputs": list(spotter.inputs),
        "hitter_inputs": list(spotter.hitter_inputs),
        "commit": commit,
        "scikit_learn": sklearn_version(),
    }


def _read_game(folder: Path, file: LabelFile, run_id: str, *, players: bool) -> SilverGame:
    silver = load(EventLog, folder / file.path)
    if silver.video_id != file.video_id:
        raise SpotterTrainError(f"{file.path} is for {silver.video_id}")
    camera = camera_for_video(FolderStore(folder), file.video_id)
    if camera is None:
        raise SpotterTrainError(f"the camera of {file.video_id} has no calibration in {folder}")
    run = folder / "runs" / run_id / file.video_id
    needed = (BALL_FILE, PLAYERS_FILE) if players else (BALL_FILE,)
    for name in needed:
        if not (run / name).exists():
            raise SpotterTrainError(
                f"{run / name} is missing. Copy the run from R2 as docs/OPERATIONS.md says"
            )
    ball = BALL.read(run / BALL_FILE)
    wrists = Wrists(read_players(run / PLAYERS_FILE)) if players else None
    view = CourtView(camera, (camera.image_size.width, camera.image_size.height))
    inputs = frame_inputs(ball, view, wrists)
    frames, times = column(ball, "frame"), column(ball, "t")
    kinds, hitters = np.full(len(frames), UNKNOWN), np.full(len(frames), UNKNOWN)
    rallies: list[tuple[Rally, Names | None]] = []
    matched: list[Names] = []
    for game in silver.games:
        reviewed = [r for r in game.rallies if r.reviewed]
        for rally in reviewed:
            _check_times(file, rally, frames, times)
        names = None
        if players and reviewed:
            assert wrists is not None
            names = match_names(_labelled_hits(inputs, frames, reviewed), wrists.pairs())
            matched.append(names)
        for rally in reviewed:
            _mark(kinds, frames, rally)
            if names is not None:
                _mark_hitters(hitters, frames, rally, names)
            rallies.append((rally, names))
    tracker = run / "ball_tracker.txt"
    record = {
        "video_id": file.video_id,
        "labels": file.path,
        "camera": f"{camera.camera_id} v{camera.version}",
        "ball_tracker": tracker.read_text().strip() if tracker.exists() else None,
        "rallies": len(rallies),
        "names": [
            {
                "matched": len(n.run_id),
                "agree": n.agree,
                "hits": n.hits,
                "swaps": [{"team": s.team, "t": s.t} for s in n.swaps],
            }
            for n in matched
        ],
    }
    return SilverGame(
        record=record,
        camera_id=camera.camera_id,
        ball=ball,
        inputs=inputs,
        kinds=kinds,
        hitters=hitters,
        rallies=rallies,
        names=matched,
    )


def _labelled_hits(
    inputs: FrameInputs, frames: np.ndarray, rallies: Sequence[Rally]
) -> list[LabelledHit]:
    """Each hit whose player is labelled, with every player's distance from the ball."""
    wrist_ft = inputs.hitter[:, :, HITTER_NAMES.index("wrist_ft")]
    return [
        LabelledHit(e.id, e.t, e.player, wrist_ft[np.searchsorted(frames, e.frame)])
        for rally in rallies
        for e in rally.events
        if isinstance(e, Hit) and e.player is not None
    ]


def _mark_hitters(hitters: np.ndarray, frames: np.ndarray, rally: Rally, names: Names) -> None:
    for event in rally.events:
        if isinstance(event, Hit) and event.id in names.run_id:
            player = PLAYER_IDS.index(names.run_id[event.id])
            hitters[np.abs(frames - event.frame) <= NEAR_FRAMES] = player


def _first_taught(rally: Rally) -> int:
    """The first frame that teaches: `BEFORE_SERVE` before the serve, or the rally's start when its
    first mark isn't a hit, because then the serve may be in the frames before it."""
    served = bool(rally.events) and rally.events[0].type == "hit"
    return rally.start_frame - BEFORE_SERVE if served else rally.start_frame


def _mark(kinds: np.ndarray, frames: np.ndarray, rally: Rally) -> None:
    """Set the kind of each frame that `rally` teaches. A frame before the serve that another rally
    has marked keeps its kind."""
    before = (frames >= _first_taught(rally)) & (frames < rally.start_frame)
    kinds[before & (kinds == UNKNOWN)] = KINDS.index("nothing")
    kinds[(frames >= rally.start_frame) & (frames <= rally.end_frame)] = KINDS.index("nothing")
    for event in rally.events:
        kinds[np.abs(frames - event.frame) <= NEAR_FRAMES] = UNKNOWN
    # Two events can share a frame. The one that comes first in KINDS is kept.
    for event in sorted(rally.events, key=lambda e: -KINDS.index(e.type)):
        kinds[frames == event.frame] = KINDS.index(event.type)


def _check_times(file: LabelFile, rally: Rally, frames: np.ndarray, times: np.ndarray) -> None:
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


def _summary(game: SilverGame) -> str:
    said = f"{len(game.rallies)} rallies, {_counts(game.kinds)}"
    for names in game.names:
        said += (
            f"; {len(names.run_id)} of {names.hits} hitters matched, {names.agree} of them nearest "
            f"the ball, {len(names.swaps)} swaps of partners"
        )
    return said


def _counts(kinds: np.ndarray) -> str:
    hits, bounces, nets = (int((kinds == k).sum()) for k in range(1, len(KINDS)))
    frames = int((kinds != UNKNOWN).sum())
    return f"{frames} frames with {hits} hits, {bounces} bounces and {nets} net touches"
