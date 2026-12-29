"""The score layer of `dink eval`: every stage's pure scorer, in table order.

Each metric ticket adds its `score_<stage>(eval_set) -> list[EvalRow]` to `SCORERS`, and its
module's `METRICS` to `METRICS`, which tells `--against` which way each metric is better.
"""

from collections.abc import Callable

from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.eval import (
    ball,
    bounces,
    calibration,
    end_reasons,
    events,
    feet,
    games,
    gpu_time,
    highlights,
    marker,
    partners,
    rallies,
    rally_winners,
    serves,
    stats,
)
from dinkdata.eval.ball import score_ball, unsized_notes
from dinkdata.eval.bounces import score_bounces, uncalibrated_notes
from dinkdata.eval.calibration import review_notes, score_calibration
from dinkdata.eval.end_reasons import end_reason_notes, score_end_reasons
from dinkdata.eval.events import score_attribution, score_events
from dinkdata.eval.feet import feet_notes, score_feet
from dinkdata.eval.games import game_notes, score_games
from dinkdata.eval.gpu_time import gpu_time_notes, score_gpu_time
from dinkdata.eval.highlights import highlight_notes, score_highlights
from dinkdata.eval.load import EvalSet
from dinkdata.eval.marker import marker_notes, score_marker
from dinkdata.eval.metrics import Metric
from dinkdata.eval.missed import missed_notes
from dinkdata.eval.partners import partner_notes, score_partners
from dinkdata.eval.rallies import (
    score_rallies,
    score_serve_states,
    swap_notes,
    unfinished_notes,
)
from dinkdata.eval.rally_winners import score_rally_winners
from dinkdata.eval.serves import score_serves
from dinkdata.eval.stats import baseline_notes, score_stats, unmapped_notes

SCORERS: list[Callable[[EvalSet], list[EvalRow]]] = [
    score_calibration,
    score_ball,
    score_events,
    score_end_reasons,
    score_attribution,
    score_bounces,
    score_stats,
    score_rallies,
    score_serve_states,
    score_serves,
    score_rally_winners,
    score_games,
    score_partners,
    score_feet,
    score_highlights,
    score_marker,
    score_gpu_time,
]
METRICS: list[Metric] = [
    *calibration.METRICS,
    *ball.METRICS,
    *events.METRICS,
    *end_reasons.METRICS,
    *bounces.METRICS,
    *stats.METRICS,
    *rallies.METRICS,
    *serves.METRICS,
    *rally_winners.METRICS,
    *games.METRICS,
    *partners.METRICS,
    *feet.METRICS,
    *highlights.METRICS,
    *marker.METRICS,
    *gpu_time.METRICS,
]


def score(eval_set: EvalSet) -> list[EvalRow]:
    return [row for scorer in SCORERS for row in scorer(eval_set)]


def notes(eval_set: EvalSet) -> list[str]:
    """The loader's notes, then the videos a scorer counts as missed or leaves out,
    and the size of the baseline."""
    return [
        *eval_set.notes,
        *review_notes(eval_set),
        *missed_notes(eval_set),
        *end_reason_notes(eval_set),
        *unsized_notes(eval_set),
        *uncalibrated_notes(eval_set),
        *unmapped_notes(eval_set),
        *unfinished_notes(eval_set),
        *swap_notes(eval_set),
        *game_notes(eval_set),
        *partner_notes(eval_set),
        *feet_notes(eval_set),
        *highlight_notes(eval_set),
        *marker_notes(eval_set),
        *baseline_notes(eval_set),
        *gpu_time_notes(eval_set),
    ]
