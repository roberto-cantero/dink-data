"""Training the rally model on silver and picking its settings there (#340). Owner: Marti.

It reads the silver games as the event spotter does (`events.train.silver_files`), so a game that
isn't a train game stops it before its labels are opened. Gold and dev never come in here.

Every score is of a camera the model never saw. `leave_out` trains on all other cameras and counts
the rallies of the one left out. `choose` picks the settings the same way, and also says how good
picking is: for each camera it picks on the others only, each of them judged by a model that saw
neither of the two. A camera for which nothing can be picked keeps today's rules in that result.

A labelled rally is found when the run has a serve within 3 s of it, one to one, as in `dink eval`.
A run's rally without such a pair is false when it starts where the labels know (`Stretch.judges`).
Today's rules are counted the same way on the same files, without the video's colours on both sides.

The hits come from the event spotter. Without them a game can be judged, to try the code, but no
settings can be picked.

`train` trains the final model on all silver games with the settings already picked, and saves it
(`play_saved`). That is `dink rallies train`.
"""

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dinkdata.contracts.ball import BALL
from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.candidates import CANDIDATES
from dinkdata.contracts.catalog import SETUPS
from dinkdata.contracts.common import CameraSetup, load
from dinkdata.contracts.game_log import EventLog, Rally
from dinkdata.contracts.games import KNOWN_SERVER_CONF
from dinkdata.contracts.players import read_players
from dinkdata.court.calibration import camera_for_video
from dinkdata.data.folder import FolderStore
from dinkdata.eval.match import MAX_SERVE_GAP_S, match_starts, overlaps
from dinkdata.events.trained import MODEL_FILE, RECORD_FILE
from dinkdata.players.ball_serves import PeopleByFrame, add_ball_serves
from dinkdata.players.flights import Flight, find_flights
from dinkdata.players.game_mode import Run, game_calls, label_runs
from dinkdata.players.play_examples import UNKNOWN, Span, Stretch
from dinkdata.players.play_hits import hits_seen
from dinkdata.players.play_inputs import HitsSeen, PlayInputs, play_inputs
from dinkdata.players.play_model import CHOSEN, PlayConfig, PlayModel, fit_trees
from dinkdata.players.play_rallies import play_serves
from dinkdata.players.play_saved import MODELS, save_play
from dinkdata.players.rallies import (
    ServeCall,
    ball_at_rest,
    build_games,
    mark_no_ball,
    serve_calls,
)
from dinkdata.players.serve_time import BallSeen, ball_seen
from dinkdata.players.stage import BALL_FILE, PLAYERS_FILE
from dinkdata.run.commit import git_commit
from dinkdata.video.reader import TOLERANCE


class PlayTrainError(ValueError):
    """The rally model can't be trained or picked on these games."""


@dataclass(frozen=True)
class PlayGame:
    """A silver game: its labels, and what a run saw of the whole recording."""

    camera_id: str
    setup: CameraSetup
    camera: CameraCalibration
    ball: BallSeen
    table: pa.Table
    people: PeopleByFrame
    flights: Sequence[Flight]
    rest_t: np.ndarray
    runs: Sequence[Run]
    """The formation's serves with their game mode, before any other serve is added."""
    stretch: Stretch
    hits: HitsSeen | None
    record: dict[str, Any] = field(default_factory=dict)
    """What training.json says of the game."""
    _inputs: dict[tuple[float, ...], PlayInputs] = field(default_factory=dict)

    @classmethod
    def of(
        cls,
        camera_id: str,
        setup: CameraSetup,
        camera: CameraCalibration,
        ball: BallSeen,
        table: pa.Table,
        calls: Sequence[ServeCall] | None,
        stretch: Stretch,
        hits: HitsSeen | None,
        record: dict[str, Any] | None = None,
    ) -> "PlayGame":
        """With `calls` None, the serves are the formation's own, as in the rallies stage."""
        flights = find_flights(ball, camera)
        found = serve_calls(table, ball, flights) if calls is None else calls
        return cls(
            camera_id, setup, camera, ball, table, PeopleByFrame(table), flights,
            ball_at_rest(ball, camera.image_size.height),
            label_runs(mark_no_ball(found, ball)), stretch, hits, record or {},
        )  # fmt: skip

    def inputs(self, windows: tuple[float, ...]) -> PlayInputs:
        if windows not in self._inputs:
            self._inputs[windows] = play_inputs(
                self.ball, self.camera, self.table, self.hits, windows=windows
            )
        return self._inputs[windows]


def read_games(
    folder: Path,
    run_id: str,
    clips: Mapping[str, Sequence[Span]],
    hits: Path | None = None,
    *,
    log: Callable[[str], None] = print,
) -> list[PlayGame]:
    """Every silver game in `folder`, which is laid out like the bucket. `clips` gives the times of
    each video's hand-clicked ball clips, empty for a video without any. `hits` is the folder that
    `dink events hits` wrote from the same run, with a folder for each video."""
    from dinkdata.events.train import silver_files

    files = silver_files(folder)
    missing = [f.video_id for f in files if f.video_id not in clips]
    if missing:
        raise PlayTrainError(f"no clips given for {', '.join(missing)}")
    games = []
    for file in files:
        silver = load(EventLog, folder / file.path)
        if silver.video_id != file.video_id:
            raise PlayTrainError(f"{file.path} is for {silver.video_id}")
        camera = camera_for_video(FolderStore(folder), file.video_id)
        if camera is None:
            raise PlayTrainError(f"the camera of {file.video_id} has no calibration in {folder}")
        run = folder / "runs" / run_id / file.video_id
        ball = ball_seen(BALL.read(run / BALL_FILE))
        table = read_players(run / PLAYERS_FILE)
        said = spotter = None
        if hits is not None:
            said, spotter = _read_hits(hits / file.video_id, run_id, camera.camera_id, ball, table)
        stretch = Stretch.of([g.rallies for g in silver.games], clips[file.video_id])
        _check_times(file.path, stretch.rallies, ball)
        tracker = run / "ball_tracker.txt"
        record = {
            "video_id": file.video_id,
            "labels": file.path,
            "camera": f"{camera.camera_id} v{camera.version}",
            "ball_tracker": tracker.read_text().strip() if tracker.exists() else None,
            "rallies": len(stretch.rallies),
            "known_gaps": len(stretch.quiet),
            "clips": [list(clip) for clip in clips[file.video_id]],
            "hits": spotter,
        }
        games.append(
            PlayGame.of(
                camera.camera_id, camera.setup, camera, ball, table, None, stretch, said, record
            )
        )
        log(f"{file.video_id}: {len(stretch.rallies)} rallies, {len(stretch.quiet)} known gaps")
    return games


def _read_hits(
    folder: Path, run_id: str, camera_id: str, ball: BallSeen, table: pa.Table
) -> tuple[HitsSeen, dict[str, Any]]:
    """A game's hits, and which spotter found them. It must have learned from the same run, and
    never from this game's camera, or it is surer here than on a new game."""
    from dinkdata.events.left_out import HITS_FILE
    from dinkdata.events.stage import CANDIDATES_FILE

    if not (folder / RECORD_FILE).exists():
        raise PlayTrainError(f"the hits in {folder} are not finished. Run `dink events hits`")
    record = json.loads((folder / RECORD_FILE).read_text())
    if record["config"]["run"] != run_id:
        raise PlayTrainError(f"the spotter of {folder} learned from another run than {run_id}")
    if any(game["camera"].split()[0] == camera_id for game in record["games"]):
        raise PlayTrainError(f"the spotter of {folder} learned from the camera it judges")
    every_frame = pq.read_table(folder / HITS_FILE)
    seen = hits_seen(every_frame, CANDIDATES.read(folder / CANDIDATES_FILE), ball, table)
    learned = [
        {key: game[key] for key in ("video_id", "labels", "camera") if key in game}
        for game in record["games"]
    ]
    return seen, {"commit": record.get("commit"), "games": learned}


def read_clips(path: Path) -> dict[str, list[Span]]:
    """The times of the hand-clicked ball clips, from a JSON file that gives each video's id a list
    of `[start, end]` in seconds. A video without clips needs an empty list."""
    try:
        clips = {
            video_id: [(float(start), float(end)) for start, end in spans]
            for video_id, spans in json.loads(path.read_text()).items()
        }
    except (AttributeError, TypeError, ValueError) as error:
        raise PlayTrainError(
            f"the clips in {path} aren't a list of [start, end] for each video id"
        ) from error
    if any(start >= end for spans in clips.values() for start, end in spans):
        raise PlayTrainError(f"{path} has clips that end before they start")
    return clips


def _check_times(path: str, rallies: Sequence[Rally], ball: BallSeen) -> None:
    """Labels made from another copy of the video would teach the wrong moments (ADR 0001)."""
    for r in rallies:
        for frame, t in ((r.start_frame, r.start_t), (r.end_frame, r.end_t)):
            row = int(np.searchsorted(ball.clock_frame, frame))
            if (
                row >= len(ball.clock_frame)
                or ball.clock_frame[row] != frame
                or abs(ball.clock_t[row] - t) > TOLERANCE
            ):
                raise PlayTrainError(f"{r.id} of {path} doesn't match the times of ball.parquet")


def fit(games: Sequence[PlayGame], config: PlayConfig) -> PlayModel:
    """Train on what the labels of `games` know."""
    x, y = [], []
    names: tuple[str, ...] = ()
    for game in games:
        inputs = game.inputs(config.windows)
        kinds = game.stretch.examples(inputs.t)
        known = kinds != UNKNOWN
        x.append(inputs.values[known])
        y.append(kinds[known])
        names = inputs.names
    taught = np.concatenate(y)
    if len(np.unique(taught)) < 2:
        raise PlayTrainError("the labels need rallies and known gaps between them")
    return PlayModel(fit_trees(np.concatenate(x), taught, names, config), config)


def train(
    folder: Path,
    version: str,
    run_id: str,
    clips: Mapping[str, Sequence[Span]],
    hits: Path,
    config: PlayConfig = CHOSEN,
    *,
    log: Callable[[str], None] = print,
) -> Path:
    """Train version `version` on all silver games in `folder`, and save it there. Returns its
    `model.pkl`. The other arguments are those of `read_games`."""
    out = folder / MODELS / version
    if (out / MODEL_FILE).exists():
        raise PlayTrainError(f"{out / MODEL_FILE} exists, and a finished version is never replaced")
    games = read_games(folder, run_id, clips, hits, log=log)
    model = fit(games, config)
    about = {"run": run_id, "games": [g.record for g in games], "commit": git_commit()}
    path = save_play(model, about, out)
    log(f"trained on {len(games)} games, wrote {path}")
    return path


@dataclass(frozen=True)
class Count:
    """What a run found of the labelled rallies. The counts of several games add up."""

    labelled: int = 0
    found: int = 0
    false: int = 0
    unseen: int = 0
    """The labelled rallies that share no time with any run rally, as counted on #328."""
    beside: int = 0
    """The false rallies that share no time with any labelled one."""
    swallowed: int = 0
    """The run rallies that cover part of more than one labelled rally."""
    unknown_server: int = 0
    """Of the found and the false rallies, those whose server is unknown."""
    unknown_team: int = 0
    """Of the same, those whose serving team is unknown too."""

    @classmethod
    def of(cls, stretch: Stretch, run: Sequence[Rally]) -> "Count":
        pairs = match_starts(stretch.rallies, run, MAX_SERVE_GAP_S)
        paired = {r.id for _, r in pairs}
        false = [r for r in run if r.id not in paired and stretch.judges(r.start_t)]
        judged = [r for _, r in pairs] + false
        shared = {r.id: sum(overlaps(r, s) for s in stretch.rallies) for r in run}
        return cls(
            labelled=len(stretch.rallies),
            found=len(pairs),
            false=len(false),
            unseen=sum(not any(overlaps(s, r) for r in run) for s in stretch.rallies),
            beside=sum(not shared[r.id] for r in false),
            swallowed=sum(n > 1 for n in shared.values()),
            unknown_server=sum(r.serve.conf < KNOWN_SERVER_CONF for r in judged),
            unknown_team=sum(r.conf == 0 for r in judged),
        )

    def __add__(self, other: "Count") -> "Count":
        return Count(*(getattr(self, f.name) + getattr(other, f.name) for f in fields(self)))

    @property
    def false_share(self) -> float:
        return self.false / max(self.found + self.false, 1)


def _count(game: PlayGame, serves: Callable[[Sequence[ServeCall]], list[ServeCall]]) -> Count:
    runs = [replace(r, calls=serves(r.calls)) if r.type == "game" else r for r in game.runs]
    times = game.ball.clock_t
    games = build_games(
        game_calls(runs), times, game.ball.t, game.rest_t,
        last_t=float(times[-1]), flights=game.flights,
    )  # fmt: skip
    return Count.of(game.stretch, [r for g in games for r in g.rallies])


def count_today(game: PlayGame) -> Count:
    """What today's rules find."""
    return _count(game, lambda c: add_ball_serves(c, game.flights, game.ball, game.table))


def count(game: PlayGame, model: PlayModel) -> Count:
    """What the model finds."""
    play = model.play(game.inputs(model.config.windows))
    return _count(
        game, lambda c: play_serves(c, play, game.flights, game.ball, game.people, game.hits)
    )


def _total(counts: Iterable[Count]) -> Count:
    return sum(counts, Count())


def _cameras(games: Sequence[PlayGame]) -> list[str]:
    return sorted({g.camera_id for g in games})


def today(*games: PlayGame) -> Count:
    return _total(count_today(g) for g in games)


Rows = dict[PlayConfig, Count]
"""What each setting finds."""


def _judged_without(
    games: Sequence[PlayGame], left_out: Iterable[str], configs: Sequence[PlayConfig]
) -> dict[str, Rows]:
    """The rows of each camera in `left_out`, by models that saw none of them."""
    left_out = set(left_out)
    others = [g for g in games if g.camera_id not in left_out]
    rows: dict[str, Rows] = {camera: {} for camera in left_out}
    by_trees: dict[tuple, list[PlayConfig]] = {}
    for config in configs:
        by_trees.setdefault(config.trees, []).append(config)
    for same in by_trees.values():
        model = fit(others, same[0])
        for camera in left_out:
            mine = [g for g in games if g.camera_id == camera]
            for config in same:
                read = replace(model, config=config)
                rows[camera][config] = _total(count(g, read) for g in mine)
    return rows


def leave_out(games: Sequence[PlayGame], configs: Sequence[PlayConfig]) -> dict[str, Rows]:
    """By camera, what each setting finds there when the model trains on all the others."""
    cameras = _cameras(games)
    if len(cameras) < 2:
        raise PlayTrainError("leaving a camera out needs games from at least 2 cameras")
    return {c: _judged_without(games, [c], configs)[c] for c in cameras}


def pick(rows: Rows, before: Count) -> PlayConfig | None:
    """The setting with the most found minus false rallies, among those that beat `before`, today's
    rules on the same games. Such a setting finds more or has fewer false ones, and is worse on
    neither. None when there is none. A tie goes to fewer false rallies, and then to the simpler
    setting."""
    allowed = [
        (false - found, false, c.rounds, c.leaves, len(c.windows), c.at_least, c.join_s, c)
        for c, count in rows.items()
        if (found := count.found) >= before.found
        and (false := count.false) <= before.false
        and (found, false) != (before.found, before.false)
    ]
    return min(allowed, key=lambda row: row[:-1])[-1] if allowed else None


@dataclass(frozen=True)
class Choice:
    final: PlayConfig | None
    """The setting picked on every camera. None when no setting beats today's rules."""
    picks: dict[str, PlayConfig | None]
    """For each camera, the setting picked on the others alone."""
    left_out: dict[str, Count]
    """What that pick finds on the camera, with a model trained on the others."""
    before: dict[str, Count]
    """What today's rules find there."""


def choose(
    games: Sequence[PlayGame],
    configs: Sequence[PlayConfig],
    *,
    log: Callable[[str], None] = lambda _: None,
) -> Choice:
    """Pick the settings on silver, and score the picking with every camera left out in turn."""
    if any(g.hits is None for g in games):
        raise PlayTrainError("settings are only picked with the hits of every game")
    cameras = _cameras(games)
    if len(cameras) < 3:
        raise PlayTrainError("picking for a camera left out needs games from at least 3 cameras")
    before = {c: today(*(g for g in games if g.camera_id == c)) for c in cameras}
    pairs: dict[tuple[str, str], Rows] = {}
    """What each setting finds on the first camera, judged without either of the two."""
    for a, b in combinations(cameras, 2):
        rows = _judged_without(games, [a, b], configs)
        pairs[a, b], pairs[b, a] = rows[a], rows[b]
        log(f"{len(pairs) // 2} of {len(cameras) * (len(cameras) - 1) // 2} pairs of cameras")
    alone = leave_out(games, configs)

    def picked(on: Sequence[str], rows_of: Callable[[str], Rows]) -> PlayConfig | None:
        summed = {config: _total(rows_of(c)[config] for c in on) for config in configs}
        return pick(summed, _total(before[c] for c in on))

    picks: dict[str, PlayConfig | None] = {}
    for camera in cameras:
        others = [c for c in cameras if c != camera]
        picks[camera] = picked(others, lambda c, out=camera: pairs[c, out])
    left_out = {c: before[c] if (config := picks[c]) is None else alone[c][config] for c in cameras}
    return Choice(picked(cameras, alone.__getitem__), picks, left_out, before)


def table(rows: Sequence[tuple[str, CameraSetup, Count, Count]]) -> str:
    """Today's rules beside the model as a Markdown table: a row for each camera, given as its id,
    its setup and the two counts, then one for all of them and one for each setup. The cameras get
    numbers, because an id never goes into an issue."""

    def line(name: str, setup: str, before: Count, after: Count) -> str:
        pair = (before, after)
        cells = [name, setup]
        cells += [f"{c.found} of {c.labelled}" for c in pair]
        cells += [f"{c.false} ({c.false_share:.1%})" for c in pair]
        for name in ("unseen", "beside", "swallowed", "unknown_server", "unknown_team"):
            cells.append(" / ".join(str(getattr(c, name)) for c in pair))
        return f"| {' | '.join(cells)} |"

    lines = [
        "| Camera | Setup | Found today | Found by the model | False today | False by the model "
        "| Never overlapped | False and beside every rally | Covers two rallies "
        "| Unknown server | Unknown team |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines += [line(str(n), setup, b, a) for n, (_, setup, b, a) in enumerate(rows, 1)]
    for setup in ("all", *SETUPS):
        some = [(b, a) for _, s, b, a in rows if setup in ("all", s)]
        if some:
            totals = [_total(part) for part in zip(*some, strict=True)]
            lines.append(line(setup, "", totals[0], totals[1]))
    return "\n".join(lines)
