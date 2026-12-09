"""The bounce rows: position error, in/out accuracy and close-call rate (docs/EVAL.md).

Gold pixels become feet with the calibration the run used. A video whose events.json names no
calibration is left out, because the run had no way to place a bounce or tell a close call. A
setup with no other video is `not_measured`.
"""

import math

from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.contracts.events import Bounce
from dinkdata.eval.events import scored_games, unscored
from dinkdata.eval.load import GOLD_EVENTS, EvalSet
from dinkdata.eval.metrics import Metric
from dinkdata.eval.ratios import GameRatio, ratio_rows

STAGE = "bounces"
POSITION = "position_error_ft"
IN_OUT = "in_out_accuracy"
CLOSE_CALL = "close_call_rate"
NO_CALIBRATION = "no events.json names a calibration"
"""The reason of a game whose run named no calibration."""
METRICS = [
    Metric(STAGE, POSITION, better="lower", gold=(GOLD_EVENTS,)),
    Metric(STAGE, IN_OUT, better="higher", gold=(GOLD_EVENTS,)),
    Metric(STAGE, CLOSE_CALL, better="information", gold=(GOLD_EVENTS,)),
]


def score_bounces(eval_set: EvalSet) -> list[EvalRow]:
    """The mean position error in feet and the in/out accuracy over matched bounces, then the
    share of run bounces flagged `close_call`, over those paired or inside a gold game.

    A matched bounce with no position in the run has no distance, so it is left out of the
    position error. It counts as a wrong in/out call, so leaving hard bounces null can't raise
    the accuracy. Bounces the labeller couldn't see are left out of both.
    """
    skipped = unscored(eval_set, STAGE, [POSITION, IN_OUT, CLOSE_CALL])
    if skipped is not None:
        return skipped
    position, in_out, close = [], [], []
    for g in scored_games(eval_set):
        setup = g.video.setup
        if g.video.camera is None:
            for games in (position, in_out, close):
                games.append(GameRatio(setup, 0, 0, NO_CALIBRATION))
            continue
        matched = [
            (gold, run)
            for gold, run in g.pairs
            if isinstance(gold, Bounce) and isinstance(run, Bounce)
        ]
        errors = [
            math.dist(gold.court_xy, run.court_xy)
            for gold, run in matched
            if gold.court_xy is not None and run.court_xy is not None
        ]
        position.append(
            GameRatio(setup, math.fsum(errors), len(errors), "no matched bounce has both positions")
        )
        calls = [gold.in_ == run.in_ for gold, run in matched if gold.in_ is not None]
        in_out.append(GameRatio(setup, sum(calls), len(calls), "gold saw no matched bounce"))
        flags = [e.close_call for e in g.run if isinstance(e, Bounce)]
        close.append(GameRatio(setup, sum(flags), len(flags), "no run bounces in gold games"))
    return [
        *ratio_rows(eval_set, STAGE, POSITION, position),
        *ratio_rows(eval_set, STAGE, IN_OUT, in_out),
        *ratio_rows(eval_set, STAGE, CLOSE_CALL, close),
    ]


def uncalibrated_notes(eval_set: EvalSet) -> list[str]:
    """One note for the report per gold video whose events.json names no calibration."""
    return [
        f"{v.video_id} has event gold, but its events.json names no calibration. "
        "The bounce position, in/out and close-call rows leave it out."
        for v in eval_set.videos
        if v.event_gold_spans and v.run.events is not None and v.camera is None
    ]
