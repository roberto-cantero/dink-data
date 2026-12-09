"""The rally-winner rows (docs/EVAL.md, "Rally-winner rows").

Each row is the share of matched rallies whose run winner is gold's winner. The gold next serve
puts a rally in a group: settled when the other team or the same server serves next, unsettled
when the partner does, and the game's last rally, which has no next serve. A second split puts
each game with or without a rule deviation in its rally gold. Every row is a share of rallies
the run judged, so nothing here counts rallies won, points, games or deviations (ADR 0019).
"""

from collections.abc import Sequence
from typing import Literal

from dinkdata.contracts.common import team_of
from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.contracts.rallies import LabelGame
from dinkdata.eval.load import EvalSet
from dinkdata.eval.match import overlaps
from dinkdata.eval.metrics import Metric
from dinkdata.eval.rallies import RALLY_GOLD, GoldRally, RallyGame, rally_games, unscored
from dinkdata.eval.ratios import GameRatio, ratio_rows

STAGE = "rally_winners"
ACCURACY = "accuracy"
SETTLED = "settled_accuracy"
UNSETTLED = "unsettled_accuracy"
LAST = "last_rally_accuracy"
WITH = "games_with_deviations_accuracy"
WITHOUT = "games_without_deviations_accuracy"
METRICS = [
    Metric(STAGE, m, better="higher", gold=RALLY_GOLD)
    for m in (ACCURACY, SETTLED, UNSETTLED, LAST, WITH, WITHOUT)
]

Group = Literal["settled", "unsettled", "last"]
_EMPTY = {
    ACCURACY: "no run rally matched a gold rally with a known winner",
    SETTLED: "no matched rally is settled by the next serve",
    UNSETTLED: "no matched rally has the partner serving next",
    LAST: "no game's last rally was matched",
}
_GROUPS: list[tuple[str, Group | None]] = [
    (ACCURACY, None),
    (SETTLED, "settled"),
    (UNSETTLED, "unsettled"),
    (LAST, "last"),
]
"""Each group's metric. None takes every judged rally."""
_NO_LABELS = "no game has rally gold, which records rule deviations"
_NO_DEVIATION = "no game has a gold rule deviation"
_ALL_DEVIATED = "every game has a gold rule deviation"


def score_rally_winners(eval_set: EvalSet) -> list[EvalRow]:
    """Winner accuracy over matched rallies, for all of them, for each next-serve group, then
    for games with and without a gold rule deviation.

    A gold replay has no winner, so it is left out, and so is a gold rally whose winner nobody
    knows. A run rally with no winner, or a replay where gold has a winner, is wrong. `n` is the
    rallies judged.
    """
    metrics = [ACCURACY, SETTLED, UNSETTLED, LAST, WITH, WITHOUT]
    skipped = unscored(eval_set, STAGE, metrics)
    if skipped is not None:
        return skipped
    games: dict[str, list[GameRatio]] = {m: [] for m in metrics}
    for game in rally_games(eval_set):
        judged = _judged(game)
        setup = game.video.setup
        for metric, group in _GROUPS:
            right = [ok for g, ok in judged if group in (None, g)]
            games[metric].append(GameRatio(setup, sum(right), len(right), _EMPTY[metric]))
        deviated = _deviated(game)
        all_right = [ok for _, ok in judged]
        on = GameRatio(setup, sum(all_right), len(all_right), "")
        off = GameRatio(setup, 0, 0, _NO_LABELS)
        if deviated is None:
            games[WITH].append(off)
            games[WITHOUT].append(off)
        elif deviated:
            games[WITH].append(on)
            games[WITHOUT].append(GameRatio(setup, 0, 0, _ALL_DEVIATED))
        else:
            games[WITH].append(GameRatio(setup, 0, 0, _NO_DEVIATION))
            games[WITHOUT].append(on)
    return [row for m in metrics for row in ratio_rows(eval_set, STAGE, m, games[m])]


def _judged(game: RallyGame) -> list[tuple[Group, bool]]:
    """Each matched rally with a gold winner: its group, and whether the run named that winner."""
    after = [*game.gold[1:], None]
    groups: dict[int, Group] = {
        id(r): _group(r, nxt) for r, nxt in zip(game.gold, after, strict=True)
    }
    return [
        (groups[id(gold)], run.winner_team == gold.winner_team)
        for gold, run in game.pairs
        if not gold.replay and gold.winner_team is not None
    ]


def _group(rally: GoldRally, next_rally: GoldRally | None) -> Group:
    """The group the next serve puts the rally in. A replay's serve counts as the next serve."""
    if next_rally is None:
        return "last"
    server, after = rally.serve.server, next_rally.serve.server
    if after == server or team_of(after) != team_of(server):
        return "settled"
    return "unsettled"


def _deviated(game: RallyGame) -> bool | None:
    """Whether the game's rally gold marks a rule deviation, or None without rally gold.

    Only rally gold records rule deviations. A full-event gold game takes them from the rally
    gold games it overlaps, which it replaced.
    """
    labels: Sequence[LabelGame]
    if isinstance(game.game, LabelGame):
        labels = [game.game]
    elif game.video.gold_rallies is None:
        return None
    else:
        labels = [g for g in game.video.gold_rallies.data.games if overlaps(g, game.game)]
    if not labels:
        return None
    return any(r.rule_deviations for g in labels for r in g.rallies)
