"""`dink eval agreement`: one labeller's gold scored as if it were a run, against another's.

The events gate reads its F1 (docs/EVAL.md). The first labeller's full-event gold is the gold.
The second labeller's full-event gold stands in for the run's events.json, and the stats the
pipeline's stat code computes from it stand in for stats.json. The usual scorers then score
it, so these rows are the run's rows.

Only games that both labellers finished in full-event gold count. Both logs map their bounces
with the latest calibration of the video's catalog camera, because neither names one.
Player and team names compare as labelled, without the one team choice a run gets.

Foot clicks from both labellers add one row of agreement's own, `foot_click_agreement_ft`. It
maps both labellers' clicks with the same calibration. A video with foot clicks from both
needs no full-event gold.
"""

import tempfile
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.contracts.game_log import EventLog, Game
from dinkdata.contracts.rallies import RallyLabels
from dinkdata.contracts.stats import COUNT_STATS
from dinkdata.data import r2
from dinkdata.eval import bounces, stats
from dinkdata.eval.bounces import score_bounces
from dinkdata.eval.events import score_attribution, score_events
from dinkdata.eval.feet import score_click_agreement
from dinkdata.eval.load import (
    CATALOG_PATH,
    EvalInputError,
    EvalSet,
    EvalSplit,
    GoldFile,
    RunFiles,
    read_catalog,
    read_gold_video,
)
from dinkdata.eval.match import match_games, overlaps
from dinkdata.eval.rallies import score_rallies
from dinkdata.eval.rally_winners import score_rally_winners
from dinkdata.eval.stats import score_stats, unmapped_notes
from dinkdata.eval.unfinished import unfinished_games
from dinkdata.events.place import map_bounces
from dinkdata.stats.compute import compute_stats

RUN_ID = "agreement"
UNCALIBRATED = "the video's camera has no calibration"
SCORERS: list[Callable[[EvalSet], list[EvalRow]]] = [
    score_events,
    score_attribution,
    score_bounces,
    score_stats,
    score_rallies,
    score_rally_winners,
]
BASELINE_METRICS = {
    f"{name}_{metric}" for name in stats.JUDGED if name in COUNT_STATS for metric in stats.BASELINE
}
"""The median-count baseline judges a run, not a labeller, so agreement drops its rows."""


def csv_path(video_id: str) -> str:
    return f"eval/agreement/{video_id}.csv"


def title(eval_set: EvalSet) -> str:
    video = eval_set.videos[0]
    gold = video.gold_events or video.gold_feet
    other = eval_set.run_gold[0]
    assert gold is not None
    return f"### Agreement on {video.video_id}: {other.labeller} against {gold.labeller}"


def load_agreement_set(
    store: r2.ListingStore,
    video_id: str,
    labellers: tuple[str, str],
    *,
    eval_commit: str = "unknown",
    evaluated_at: datetime | None = None,
) -> EvalSet:
    """An `EvalSet` of one video: the first labeller's gold, with the second's in the run's place.

    Raises ValueError when either labeller has no full-event gold for the video, or no game
    has finished gold from both.
    """
    gold_labeller, other_labeller = labellers
    if gold_labeller == other_labeller:
        raise ValueError("--labellers takes two different handles")
    with tempfile.TemporaryDirectory() as work:
        catalog = read_catalog(store, Path(work))
        row = catalog.get(video_id)
        if row is None:
            raise EvalInputError(CATALOG_PATH, f"has no {video_id}")
        if row.split not in ("dev", "test"):
            raise ValueError(
                f"{video_id} is in the {row.split} split. Eval scores dev or test, never train."
            )
        split: EvalSplit = "dev" if row.split == "dev" else "test"
        gold = read_gold_video(store, row, split, gold_labeller, Path(work))
        other = read_gold_video(store, row, split, other_labeller, Path(work))
    feet = gold.gold_feet is not None and other.gold_feet is not None
    if not feet and (gold.gold_events is None or other.gold_events is None):
        pairs = ((gold_labeller, gold), (other_labeller, other))
        missing = [handle for handle, video in pairs if video.gold_events is None]
        raise ValueError(
            f"{video_id} has no full-event gold from {' or '.join(missing)}. "
            "Agreement needs full-event gold or foot clicks from both labellers."
        )
    gold_games: list[Game] = []
    other_games: list[Game] = []
    notes: list[str] = []
    if gold.gold_events is not None and other.gold_events is not None:
        gold_games, other_games, notes = _both_finished(gold.gold_events, other.gold_events)
        if not gold_games and not feet:
            raise ValueError(
                f"{video_id} has no game that both {gold_labeller} and {other_labeller} "
                "finished in full-event gold."
            )
    camera = gold.best_camera
    mapped = [what for what, used in (("bounces", gold_games), ("foot clicks", feet)) if used]
    if camera is not None:
        notes.append(
            f"Both labellers' {' and '.join(mapped)} are mapped with {camera.camera_id} "
            f"v{camera.version}, the latest calibration of the video's camera."
        )
    elif gold_games:
        notes.append(
            f"{video_id}'s camera {gold.camera_id} has no calibration. The bounce position, "
            "in/out and close-call rows leave it out."
        )
    run_gold: list[GoldFile[Any]] = []
    video = replace(
        gold,
        run=RunFiles(),
        gold_events=None,
        gold_rallies=None,
        gold_ball=None,
        gold_feet=gold.gold_feet if feet else None,
        camera=camera,
        fallback_camera=None,
    )
    if gold_games:
        assert gold.gold_events is not None and other.gold_events is not None
        run_log = _with_games(other.gold_events.data, other_games)
        if camera is not None:
            run_log = map_bounces(run_log, camera)
        gold_log = _with_games(gold.gold_events.data, gold_games)
        video = replace(
            video,
            run=RunFiles(events=run_log, stats=compute_stats(run_log, RUN_ID)),
            gold_events=replace(gold.gold_events, data=gold_log),
            gold_rallies=_rally_gold(gold.gold_rallies, gold_games),
        )
        run_gold.append(other.gold_events)
    if feet:
        assert other.gold_feet is not None
        run_gold.append(other.gold_feet)
    return EvalSet(
        run_id=RUN_ID,
        split=split,
        videos=[video],
        notes=notes,
        run_gold=run_gold,
        match_teams=False,
        eval_commit=eval_commit,
        evaluated_at=evaluated_at or datetime.now(UTC),
    )


def score_agreement(eval_set: EvalSet) -> list[EvalRow]:
    """The event, attribution, bounce, stat, rally and rally-winner rows, without the baseline's,
    when both labellers have full-event gold. The foot-click row when both have foot clicks."""
    events = eval_set.videos[0].gold_events is not None
    rows = [row for scorer in SCORERS for row in scorer(eval_set)] if events else []
    kept = [r for r in rows if not (r.stage == stats.STAGE and r.metric in BASELINE_METRICS)]
    return [*(_reworded(r) for r in kept), *score_click_agreement(eval_set, UNCALIBRATED)]


def agreement_notes(eval_set: EvalSet) -> list[str]:
    """The games left out and the calibration used, then the stat rows' note on calibration.
    The bounce rows' note speaks of a run's events.json, so agreement writes its own."""
    return [*eval_set.notes, *unmapped_notes(eval_set)]


def _reworded(row: EvalRow) -> EvalRow:
    """A bounce row whose reason blames a run's events.json, which agreement doesn't have,
    gets the real cause: the video's camera has no calibration."""
    if row.stage != bounces.STAGE or row.reason is None:
        return row
    reason = row.reason.replace(bounces.NO_CALIBRATION, UNCALIBRATED)
    return row.model_copy(update={"reason": reason})


def _both_finished(
    gold: GoldFile[EventLog], other: GoldFile[EventLog]
) -> tuple[list[Game], list[Game], list[str]]:
    """The games both labellers finished, paired by time, and a note for each one left out."""
    gold_open = set(unfinished_games(gold.data))
    other_open = set(unfinished_games(other.data))
    pairs = {g.id: r for g, r in match_games(gold.data.games, other.data.games)}
    kept: list[tuple[Game, Game]] = []
    notes = []
    for game in gold.data.games:
        partner = pairs.get(game.id)
        if game.id in gold_open:
            why = f"{gold.labeller} hasn't finished its event gold"
        elif partner is None:
            why = f"{other.labeller} has no event gold for it"
        elif partner.id in other_open:
            why = f"{other.labeller} hasn't finished its event gold"
        else:
            kept.append((game, partner))
            continue
        notes.append(f"{gold.video_id} {game.id} of {gold.labeller}: left out, because {why}.")
    paired = {r.id for r in pairs.values()}
    notes += [
        f"{other.video_id} {g.id} of {other.labeller}: left out, because {gold.labeller} has no "
        "event gold for it."
        for g in other.data.games
        if g.id not in paired
    ]
    return [g for g, _ in kept], [r for _, r in kept], notes


def _with_games(log: EventLog, games: list[Game]) -> EventLog:
    return log.model_copy(update={"games": games})


def _rally_gold(
    rallies: GoldFile[RallyLabels] | None, games: list[Game]
) -> GoldFile[RallyLabels] | None:
    """The rally gold games that overlap a scored game, or None when none does, so that
    `gold_versions` doesn't name the file. The rally rows take only rule deviations from them,
    because finished full-event gold replaces the rally gold it overlaps."""
    if rallies is None:
        return None
    kept = [g for g in rallies.data.games if any(overlaps(g, e) for e in games)]
    if not kept:
        return None
    return replace(rallies, data=rallies.data.model_copy(update={"games": kept}))
