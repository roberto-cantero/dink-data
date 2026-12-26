"""The serve-detection rows (docs/EVAL.md, "Serve-detection rows").

They say how many real serves a run finds, and how many of its serves are real. A detected serve
is the start of a run rally. The rally rows can't say this, because a rally whose serve is right
but whose end is late still counts there as missed.

Gold serves are those of the scored gold games of the rally rows. Serves pair over the whole
video first, so a serve found a moment before the gold game counts. An unpaired detected serve is
false when it starts inside a scored gold game. Its rally's end isn't read, so a wrong end can't
move a serve row. Outside those games it is left out, because it may be real play nobody labelled.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.contracts.game_log import Game
from dinkdata.contracts.rallies import LabelGame
from dinkdata.eval.load import EvalSet, VideoInputs
from dinkdata.eval.match import MAX_SERVE_GAP_S, TimeSpan, match_starts, split_by_spans
from dinkdata.eval.metrics import Metric
from dinkdata.eval.rallies import RALLY_GOLD, SERVE_STATES, gold_games, unscored
from dinkdata.eval.ratios import GameRatio, ratio_rows

FOUND = "serves_found_within_3s"
CORRECT = "serves_correct_within_3s"
FOUND_CLOSE = "serves_found_within_0_5s"
ROWS = [FOUND, CORRECT, FOUND_CLOSE]
METRICS = [Metric(SERVE_STATES, m, better="information", gold=RALLY_GOLD) for m in ROWS]

CLOSE_S = 0.5


@dataclass(frozen=True)
class _GameServes:
    """One scored gold game's serves, paired within some number of seconds."""

    gold: int
    paired: int
    unpaired_run: int
    """The detected serves without a pair that start inside the game."""


def score_serves(eval_set: EvalSet) -> list[EvalRow]:
    """The share of gold serves found within 3 s, the share of detected serves that are real, then
    the share of gold serves found within 0.5 s.

    `n` is the gold serves for the found rows, and the detected serves that count in a gold game
    for the correct row. A gold video with no events.json is all missed in the found rows. The
    correct row leaves it out, as it does any game where the run has no serve.
    """
    skipped = unscored(eval_set, SERVE_STATES, ROWS)
    if skipped is not None:
        return skipped
    found: list[GameRatio] = []
    correct: list[GameRatio] = []
    close: list[GameRatio] = []
    no_gold, no_run = "the gold games have no serves", "the run has no serves in gold games"
    for video in eval_set.videos:
        games = [g for _, g in gold_games(video)]
        for g in _pair_serves(video, games, MAX_SERVE_GAP_S):
            found.append(GameRatio(video.setup, g.paired, g.gold, no_gold))
            correct.append(GameRatio(video.setup, g.paired, g.paired + g.unpaired_run, no_run))
        for g in _pair_serves(video, games, CLOSE_S):
            close.append(GameRatio(video.setup, g.paired, g.gold, no_gold))
    return [
        *ratio_rows(eval_set, SERVE_STATES, FOUND, found),
        *ratio_rows(eval_set, SERVE_STATES, CORRECT, correct),
        *ratio_rows(eval_set, SERVE_STATES, FOUND_CLOSE, close),
    ]


def _pair_serves(
    video: VideoInputs, games: Sequence[Game | LabelGame], within_s: float
) -> list[_GameServes]:
    """Pair the video's gold and detected serves within `within_s` seconds, and count them per
    gold game."""
    run = [] if video.run.events is None else [r for g in video.run.events.games for r in g.rallies]
    pairs = match_starts([r for g in games for r in g.rallies], run, within_s)
    # Event gold and rally gold number their rallies separately, so a gold serve is known by the
    # rally itself, not by its id.
    paired_gold = {id(g) for g, _ in pairs}
    paired_run = {r.id for _, r in pairs}
    unpaired = [r for r in run if r.id not in paired_run]
    counted = []
    for game in games:
        span = TimeSpan(game.start_t, game.end_t)
        inside, unpaired = split_by_spans(unpaired, [span], lambda r: (r.start_t, r.start_t))
        paired = sum(id(r) in paired_gold for r in game.rallies)
        counted.append(_GameServes(len(game.rallies), paired, len(inside)))
    return counted
