"""The game-boundary rows (docs/EVAL.md, "Game-boundary rows").

Gold and run games pair one to one by the largest time overlap. A gold game is right when its
run game's first serve is within 3 s of gold's first serve and the run game's last rally starts
within 3 s of gold's last rally. The rows read serve times only, never rally ends, because a run
rally often ends late (K8). A gold game with no run game is missed. An unpaired run game that
overlaps a scored gold game is extra. Gold may cover only some games of a recording, so an
unpaired run game outside every gold game isn't judged. No row counts games won (ADR 0019).
"""

from collections.abc import Sequence

from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.contracts.game_log import Game
from dinkdata.contracts.rallies import LabelGame
from dinkdata.eval.load import EvalSet, VideoInputs
from dinkdata.eval.match import match_games, overlaps
from dinkdata.eval.metrics import Metric
from dinkdata.eval.rallies import RALLY_GOLD, gold_games, unscored
from dinkdata.eval.ratios import GameRatio, pooled_rows, ratio_rows

STAGE = "games"
RIGHT = "boundaries_right"
MISSED = "missed_games"
EXTRA = "extra_games"
METRICS = [
    Metric(STAGE, RIGHT, better="higher", gold=RALLY_GOLD),
    Metric(STAGE, MISSED, better="lower", gold=RALLY_GOLD),
    Metric(STAGE, EXTRA, better="lower", gold=RALLY_GOLD),
]

SERVE_GAP_S = 3.0
"""A run game's first serve, and its last rally's serve, may be this far from gold's."""
_TOLERANCE_S = 1e-9

GoldGame = Game | LabelGame


def score_games(eval_set: EvalSet) -> list[EvalRow]:
    """The share of gold games whose boundaries the run found, then the missed and extra game
    counts. `n` is the gold games. Each extra game counts in the gold game it overlaps most, so
    the interval resamples gold games."""
    skipped = unscored(eval_set, STAGE, [RIGHT, MISSED, EXTRA])
    if skipped is not None:
        return skipped
    right: list[GameRatio] = []
    missed: list[GameRatio] = []
    extra: list[GameRatio] = []
    for video in eval_set.videos:
        if not video.rally_gold_spans:
            continue
        for ok, found, extras in _judge(video):
            right.append(GameRatio(video.setup, ok, 1, ""))
            missed.append(GameRatio(video.setup, not found, 1, ""))
            extra.append(GameRatio(video.setup, extras, 1, ""))
    return [
        *ratio_rows(eval_set, STAGE, RIGHT, right),
        *pooled_rows(eval_set, STAGE, MISSED, missed, _total),
        *pooled_rows(eval_set, STAGE, EXTRA, extra, _total),
    ]


def _judge(video: VideoInputs) -> list[tuple[bool, bool, int]]:
    """For each scored gold game of the video: whether its boundaries are right, whether a run
    game paired with it, and how many extra run games count in it."""
    gold = [g for _, g in gold_games(video)]
    run = [] if video.run.events is None else video.run.events.games
    pairs = match_games(gold, run)
    run_of = {id(g): r for g, r in pairs}
    paired = {id(r) for _, r in pairs}
    extras = {id(g): 0 for g in gold}
    for game in run:
        touched = [g for g in gold if overlaps(g, game)]
        if id(game) not in paired and touched:
            extras[id(max(touched, key=lambda g, game=game: _overlap(g, game)))] += 1
    judged = []
    for g in gold:
        found = run_of.get(id(g))
        judged.append((found is not None and _right(g, found), found is not None, extras[id(g)]))
    return judged


def _overlap(gold: GoldGame, run: Game) -> float:
    return min(gold.end_t, run.end_t) - max(gold.start_t, run.start_t)


def _right(gold: GoldGame, run: Game) -> bool:
    if not gold.rallies or not run.rallies:
        return False
    return _near(gold.rallies[0].start_t, run.rallies[0].start_t) and _near(
        gold.rallies[-1].start_t, run.rallies[-1].start_t
    )


def _near(a: float, b: float) -> bool:
    return abs(a - b) <= SERVE_GAP_S + _TOLERANCE_S


def _total(games: Sequence[GameRatio]) -> float:
    return sum(g.num for g in games)
