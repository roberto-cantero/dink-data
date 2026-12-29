"""The end-reason rows (docs/EVAL.md, "End-reason rows").

Rallies pair with gold by serve within 3 s, as in the rally-winner rows. One row is the share of
those rallies where the run gives an end reason, and the other the share of the given ones that
are right. Only finished full-event gold names an end reason.

`unexplained` means that nobody can tell. A rally that gold calls `unexplained` can't be judged, so
neither row counts it. A run that says `unexplained` gives no end reason.

`dinkdata.events.compare` counts silver games with the same `count_end_reasons`.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.contracts.game_log import Rally
from dinkdata.eval.events import unscored
from dinkdata.eval.load import GOLD_EVENTS, EvalSet
from dinkdata.eval.metrics import Metric
from dinkdata.eval.rallies import RallyGame, rally_games
from dinkdata.eval.ratios import GameRatio, ratio_rows

STAGE = "events"
GIVEN = "end_reason_given"
ACCURACY = "end_reason_accuracy"
METRICS = [Metric(STAGE, m, better="higher", gold=(GOLD_EVENTS,)) for m in (GIVEN, ACCURACY)]


@dataclass(frozen=True)
class EndReasons:
    """The counts of one game."""

    paired: int
    """Labelled rallies that pair with a run rally."""
    unexplained: int
    """Paired rallies whose label is `unexplained`. `given` and `right` leave them out."""
    given: int
    """Paired rallies with a known label where the run gives an end reason."""
    right: int
    """Rallies in `given` where the run's end reason is the label's."""

    @property
    def known(self) -> int:
        """The paired rallies whose end reason the labels know."""
        return self.paired - self.unexplained


def count_end_reasons(pairs: Iterable[tuple[Rally, Rally]]) -> EndReasons:
    """The counts over (labelled, run) rallies. Raises ValueError for a labelled one without an end
    reason, whose labels aren't finished."""
    ends = [(label.end_reason, run.end_reason) for label, run in pairs]
    if any(label is None for label, _ in ends):
        raise ValueError("a labelled rally has no end reason, so its labels aren't finished")
    known = [(label, run) for label, run in ends if label != "unexplained"]
    given = [(label, run) for label, run in known if run not in (None, "unexplained")]
    return EndReasons(
        paired=len(ends),
        unexplained=len(ends) - len(known),
        given=len(given),
        right=sum(label == run for label, run in given),
    )


def score_end_reasons(eval_set: EvalSet) -> list[EvalRow]:
    """The share of matched rallies with an end reason from the run, then the share of those that
    are right. `n` is the rallies each share is over."""
    skipped = unscored(eval_set, STAGE, [GIVEN, ACCURACY])
    if skipped is not None:
        return skipped
    given, right = [], []
    for game, ends in _counted(eval_set):
        setup = game.video.setup
        no_match = "no run rally matched a gold rally with a known end reason"
        no_reason = "the run gives no end reason on a matched rally" if ends.known else no_match
        given.append(GameRatio(setup, ends.given, ends.known, no_match))
        right.append(GameRatio(setup, ends.right, ends.given, no_reason))
    return [
        *ratio_rows(eval_set, STAGE, GIVEN, given),
        *ratio_rows(eval_set, STAGE, ACCURACY, right),
    ]


def end_reason_notes(eval_set: EvalSet) -> list[str]:
    """How many matched rallies the rows leave out because gold can't say how they ended."""
    counts = [ends for _, ends in _counted(eval_set)]
    unexplained, paired = sum(c.unexplained for c in counts), sum(c.paired for c in counts)
    if not unexplained:
        return []
    return [
        f"The end-reason rows leave out {unexplained} of {paired} matched rallies, because gold "
        "calls their end unexplained."
    ]


def _counted(eval_set: EvalSet) -> list[tuple[RallyGame, EndReasons]]:
    """Every finished full-event gold game with its counts."""
    return [
        (game, count_end_reasons((g, r) for g, r in game.serve_pairs if isinstance(g, Rally)))
        for game in rally_games(eval_set)
        if game.source == GOLD_EVENTS
    ]
