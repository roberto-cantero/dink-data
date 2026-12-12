"""Gold videos the run skipped (docs/EVAL.md, "Matching").

When a stage's run file exists on some video of the split, a video that has the stage's gold but
not the file counts as all missed. Otherwise skipping hard videos would raise recall. `not_run`
is only for a stage with no file on any video of the split.

A scorer names its run file and its gold in a `Stage` and adds it to `STAGES`, which is what the
report's notes list. Rows over matched items, such as partner identity, leave such a video out
instead. Their scorers keep their `Stage` out of `STAGES` and write their own note.
"""

from collections.abc import Callable
from dataclasses import dataclass

from dinkdata.eval.load import EvalSet, VideoInputs


@dataclass(frozen=True)
class Stage:
    """A run file and the gold that scores it."""

    file: str
    gold: str
    has_file: Callable[[VideoInputs], bool]
    has_gold: Callable[[VideoInputs], bool]


BALL_STAGE = Stage(
    "ball.parquet",
    "ball labels",
    lambda v: v.run.ball is not None,
    lambda v: v.gold_ball is not None,
)
EVENTS_STAGE = Stage(
    "events.json",
    "event gold",
    lambda v: v.run.events is not None,
    lambda v: bool(v.event_gold_spans),
)
STATS_STAGE = Stage(
    "stats.json",
    "event gold",
    lambda v: v.run.stats is not None,
    lambda v: bool(v.event_gold_spans),
)
RALLIES_STAGE = Stage(
    "events.json",
    "rally gold",
    lambda v: v.run.events is not None,
    lambda v: v.gold_rallies is not None,
)
"""A video with only event gold already has the events note, which covers the rally rows too."""
FEET_STAGE = Stage(
    "players.parquet",
    "foot clicks",
    lambda v: v.run.players is not None,
    lambda v: v.gold_feet is not None,
)
MARKER_STAGE = Stage(
    "players.parquet",
    "named foot clicks",
    lambda v: v.run.players is not None,
    lambda v: v.gold_named_feet is not None,
)
STAGES = [BALL_STAGE, EVENTS_STAGE, STATS_STAGE, RALLIES_STAGE, FEET_STAGE, MARKER_STAGE]


def stage_has_run(eval_set: EvalSet, stage: Stage) -> bool:
    """False when no video of the split has the stage's file, so its rows are `not_run`."""
    return any(stage.has_file(v) for v in eval_set.videos)


def missed_videos(eval_set: EvalSet, stage: Stage) -> list[VideoInputs]:
    """The videos that count as all missed: gold but no file, in a stage that has run."""
    if not stage_has_run(eval_set, stage):
        return []
    return [v for v in eval_set.videos if stage.has_gold(v) and not stage.has_file(v)]


def missed_notes(eval_set: EvalSet) -> list[str]:
    """One note for the report per missed video and stage."""
    return [
        f"{v.video_id} has {stage.gold} but no {stage.file} in the run. It counts as all missed."
        for stage in STAGES
        for v in missed_videos(eval_set, stage)
    ]
