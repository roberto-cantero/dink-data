"""The foot-error rows: how far the run's foot points are from foot clicks (docs/EVAL.md).

Foot clicks (`foot_labels`) mark the 4 players on serve frames: a pixel on the floor midway
between a player's feet, or the player hidden or out of frame. Only frames with all 4 players
marked count. Gold pixels become court feet with the calibration the run's events.json names,
because the run placed its feet with it. A video whose run names none is left out of the error
and missed rows.

On each frame, the run's foot points are the `players.parquet` rows with a `player_id` and a
`foot_court`. Gold and run points pair by the smallest total distance, with no cutoff and
without player ids, so identity mistakes stay in the partner-identity rows. The error is the
median distance in feet over paired feet, overall and split at the net by the gold point. A
visible clicked foot with no run foot left to pair is missed. A clicked video the run skipped
counts as all missed. The out-of-frame share needs only the clicks.
"""

import itertools
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.eval_rows import EvalRow, Status
from dinkdata.contracts.feet import PLAYERS_PER_FRAME
from dinkdata.court.floor import image_to_court
from dinkdata.court.zones import NET_Y
from dinkdata.eval.load import FEET_KIND, EvalSet
from dinkdata.eval.metrics import Metric
from dinkdata.eval.missed import FEET_STAGE, stage_has_run
from dinkdata.eval.ratios import GameRatio, pooled_rows, ratio_rows

STAGE = "players"
ERROR = "foot_error_ft"
ERROR_NEAR = "foot_error_ft_near"
ERROR_FAR = "foot_error_ft_far"
MISSED = "foot_missed"
OUT_OF_FRAME = "foot_out_of_frame"
AGREEMENT = "foot_click_agreement_ft"
ERRORS = (ERROR, ERROR_NEAR, ERROR_FAR)
METRICS = [
    Metric(STAGE, ERROR, better="lower", gold=(FEET_KIND,)),
    Metric(STAGE, ERROR_NEAR, better="lower", gold=(FEET_KIND,)),
    Metric(STAGE, ERROR_FAR, better="lower", gold=(FEET_KIND,)),
    Metric(STAGE, MISSED, better="lower", gold=(FEET_KIND,)),
    Metric(STAGE, OUT_OF_FRAME, better="information", gold=(FEET_KIND,)),
]

Point = tuple[float, float]
DECIMALS = 2
"""Paired distances are rounded to 0.01 ft. A pixel covers more than that anywhere on the
court, so the float32 pixels in foot_labels never show up as error."""


@dataclass(frozen=True)
class FootErrors(GameRatio):
    """One video's paired distances in feet. `den` is how many."""

    errors: tuple[float, ...] = ()


@dataclass(frozen=True)
class _Clicks:
    """One video's finished frames: each frame's visible clicks in pixels, and its entries."""

    visible: dict[int, list[Point]]
    entries: int
    out_of_frame: int


def score_feet(eval_set: EvalSet) -> list[EvalRow]:
    """The median foot error in feet, overall, near and far, the missed share and the
    out-of-frame share."""
    clicked = {v.video_id: _finished(v.gold_feet.data) for v in eval_set.videos if v.gold_feet}
    if not clicked:
        return _all(eval_set, "no video of the split has foot clicks")
    if not any(c.entries for c in clicked.values()):
        return _all(eval_set, "no frame has all 4 players marked")
    videos = [v for v in eval_set.videos if v.video_id in clicked]
    out_of_frame = [
        GameRatio(v.setup, clicked[v.video_id].out_of_frame, clicked[v.video_id].entries, "")
        for v in videos
        if clicked[v.video_id].entries
    ]
    out_rows = ratio_rows(eval_set, STAGE, OUT_OF_FRAME, out_of_frame)
    if not stage_has_run(eval_set, FEET_STAGE):
        reason = "the run has no players.parquet"
        return [*_rows(eval_set, "not_run", reason), *out_rows]
    empty = {
        ERROR: "no clicked foot has a run foot to pair",
        ERROR_NEAR: "no clicked foot in the near half has a run foot to pair",
        ERROR_FAR: "no clicked foot in the far half has a run foot to pair",
    }
    errors: dict[str, list[FootErrors]] = {m: [] for m in ERRORS}
    missed: list[GameRatio] = []
    for v in videos:
        c = clicked[v.video_id]
        visible = sum(len(points) for points in c.visible.values())
        if v.run.players is None:
            missed.append(GameRatio(v.setup, visible, visible, "no visible clicked foot"))
            continue
        if v.camera is None:
            continue
        found = _distances(c, v.run.players, v.camera)
        for metric, values in zip(ERRORS, found.errors, strict=True):
            game = FootErrors(v.setup, 0, len(values), empty[metric], errors=tuple(values))
            errors[metric].append(game)
        missed.append(GameRatio(v.setup, found.missed, found.gold, "no visible clicked foot"))
    if not missed:
        reason = "no video with foot clicks has a calibration in its events.json"
        return [*_rows(eval_set, "not_measured", reason), *out_rows]
    rows = []
    for metric in ERRORS:
        games = errors[metric] or [FootErrors(None, 0, 0, empty[metric])]
        rows += pooled_rows(eval_set, STAGE, metric, games, _median)
    return [*rows, *ratio_rows(eval_set, STAGE, MISSED, missed), *out_rows]


def feet_notes(eval_set: EvalSet) -> list[str]:
    """One note for the report per clicked video the error rows leave out."""
    if not stage_has_run(eval_set, FEET_STAGE):
        return []
    return [
        f"{v.video_id} has foot clicks, but its events.json names no calibration. "
        "The foot error and missed rows leave it out."
        for v in eval_set.videos
        if v.gold_feet is not None and v.run.players is not None and v.camera is None
    ]


@dataclass(frozen=True)
class _Found:
    errors: tuple[list[float], list[float], list[float]]
    """Distances overall, in the near half and in the far half."""
    gold: int
    missed: int


def _distances(clicks: _Clicks, players: pa.Table, camera: CameraCalibration) -> _Found:
    run = _run_feet(players, set(clicks.visible))
    overall: list[float] = []
    near: list[float] = []
    far: list[float] = []
    gold_count = missed = 0
    for frame, pixels in clicks.visible.items():
        gold = _court(pixels, camera)
        pairs = _pairs(gold, run.get(frame, []))
        gold_count += len(gold)
        missed += len(gold) - len(pairs)
        for g, r in pairs:
            distance = round(math.dist(g, r), DECIMALS)
            overall.append(distance)
            (near if g[1] >= NET_Y else far).append(distance)
    return _Found((overall, near, far), gold_count, missed)


def score_click_agreement(eval_set: EvalSet, uncalibrated: str) -> list[EvalRow]:
    """For `dink eval agreement`: the median distance in feet between two labellers' clicks.

    The first labeller's clicks are the video's `gold_feet` and the second's are in `run_gold`.
    Only frames both finished count. On each, the feet both clicked pair by the smallest total
    distance, as in `score_feet`. A foot one labeller marked hidden or out of frame has no
    partner. No row comes when the video lacks clicks from either labeller.
    """
    others = {f.video_id: f for f in eval_set.run_gold if f.kind == FEET_KIND}
    games = []
    for v in eval_set.videos:
        other = others.get(v.video_id)
        if v.gold_feet is None or other is None:
            continue
        camera = v.best_camera
        if camera is None:
            games.append(FootErrors(v.setup, 0, 0, uncalibrated))
            continue
        first, second = _finished(v.gold_feet.data), _finished(other.data)
        distances = [
            round(math.dist(a, b), DECIMALS)
            for frame in sorted(set(first.visible) & set(second.visible))
            for a, b in _pairs(
                _court(first.visible[frame], camera), _court(second.visible[frame], camera)
            )
        ]
        empty = "no frame that both labellers finished has a foot both clicked"
        games.append(FootErrors(v.setup, 0, len(distances), empty, errors=tuple(distances)))
    return pooled_rows(eval_set, STAGE, AGREEMENT, games, _median) if games else []


def _court(pixels: list[Point], camera: CameraCalibration) -> list[Point]:
    """Clicked pixels as court feet, without those the floor mapping can't place."""
    if not pixels:
        return []
    size = (camera.image_size.width, camera.image_size.height)
    court = image_to_court(camera, np.array(pixels), video_size=size)
    return [(float(x), float(y)) for x, y in court if np.isfinite(x) and np.isfinite(y)]


def _finished(table: pa.Table) -> _Clicks:
    """The frames with all 4 players marked."""
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for row in table.to_pylist():
        by_frame[row["frame"]].append(row)
    finished = {f: rows for f, rows in by_frame.items() if len(rows) == PLAYERS_PER_FRAME}
    return _Clicks(
        visible={
            f: [(r["x"], r["y"]) for r in rows if r["status"] == "visible"]
            for f, rows in finished.items()
        },
        entries=sum(len(rows) for rows in finished.values()),
        out_of_frame=sum(r["status"] == "out_of_frame" for rows in finished.values() for r in rows),
    )


def _run_feet(players: pa.Table, frames: set[int]) -> dict[int, list[Point]]:
    """The run's foot points on `frames`, from rows with a player id and a foot point."""
    on_frames = np.isin(players.column("frame").to_numpy(), sorted(frames))
    part = players.filter(pa.array(on_frames))
    found: dict[int, list[Point]] = defaultdict(list)
    for frame, player, foot in zip(
        part.column("frame").to_pylist(),
        part.column("player_id").to_pylist(),
        part.column("foot_court").to_pylist(),
        strict=True,
    ):
        if player is not None and foot is not None:
            found[frame].append((foot[0], foot[1]))
    return found


def _pairs(gold: Sequence[Point], run: Sequence[Point]) -> list[tuple[Point, Point]]:
    """Gold and run points paired one to one with the smallest total distance. A frame has
    at most a few players, so every assignment is tried."""
    if not gold or not run:
        return []
    if len(gold) <= len(run):
        best = min(
            itertools.permutations(range(len(run)), len(gold)),
            key=lambda p: math.fsum(math.dist(gold[i], run[j]) for i, j in enumerate(p)),
        )
        return [(gold[i], run[j]) for i, j in enumerate(best)]
    best = min(
        itertools.permutations(range(len(gold)), len(run)),
        key=lambda p: math.fsum(math.dist(gold[i], run[j]) for j, i in enumerate(p)),
    )
    return [(gold[i], run[j]) for j, i in enumerate(best)]


def _median(games: Sequence[FootErrors]) -> float:
    values = [e for g in games for e in g.errors]
    return float(np.median(values)) if values else math.nan


def _rows(eval_set: EvalSet, status: Status, reason: str) -> list[EvalRow]:
    return [eval_set.row(STAGE, m, "all", status=status, reason=reason) for m in (*ERRORS, MISSED)]


def _all(eval_set: EvalSet, reason: str) -> list[EvalRow]:
    return [
        eval_set.row(STAGE, m, "all", status="not_measured", reason=reason)
        for m in (*ERRORS, MISSED, OUT_OF_FRAME)
    ]
