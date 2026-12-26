"""The rally-winner rows (docs/EVAL.md, "Rally-winner rows").

Rallies match by serve time within 3 s, whatever their ends (`RallyGame.serve_pairs`). Each
accuracy row is the share of matched rallies whose run winner is gold's winner, read through the
recording's one A/B team choice (`dinkdata.eval.teams`). The gold next serve puts a rally in a
group: settled when the other team or the same server serves next, unsettled when the partner
does, and the game's last rally, which has no next serve. A second split puts each game with or
without a rule deviation in its rally gold. The settled share is the share of gold rallies with a
known winner that the next serve settles, matched or not, which tells how much of the game the M2
gate covers. Every row is a share, so nothing here counts rallies won, points, games or deviations
(ADR 0019).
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
SETTLED_SHARE = "settled_share"
UNSETTLED = "unsettled_accuracy"
LAST = "last_rally_accuracy"
WITH_DEVIATIONS = "games_with_deviations_accuracy"
WITHOUT_DEVIATIONS = "games_without_deviations_accuracy"

Group = Literal["settled", "unsettled", "last"]
_NOTHING_JUDGED = "no run rally matched a gold rally with a known winner"
_GROUPS: list[tuple[str, Group | None, str]] = [
    (ACCURACY, None, _NOTHING_JUDGED),
    (SETTLED, "settled", "no matched rally is settled by the next serve"),
    (UNSETTLED, "unsettled", "no matched rally has the partner serving next"),
    (LAST, "last", "no game's last rally was matched"),
]
"""Each next-serve metric, its group, and its reason when no game has a rally in it. The group
None takes every judged rally."""
_NAMES = [ACCURACY, SETTLED, SETTLED_SHARE, UNSETTLED, LAST, WITH_DEVIATIONS, WITHOUT_DEVIATIONS]
METRICS = [
    Metric(STAGE, m, better="information" if m == SETTLED_SHARE else "higher", gold=RALLY_GOLD)
    for m in _NAMES
]

_NO_LABELS = "no game has rally gold, which records rule deviations"
_NO_DEVIATION = "no game has a gold rule deviation"
_NO_GOLD_WINNER = "no gold rally has a known winner"
_ALL_DEVIATED = "every game has a gold rule deviation"


def score_rally_winners(eval_set: EvalSet) -> list[EvalRow]:
    """Winner accuracy over matched rallies, for all of them, for each next-serve group, then
    for games with and without a gold rule deviation. The settled share sits after the settled
    accuracy, with `n` the gold rallies with a known winner.

    A gold replay has no winner, so it is left out, and so is a gold rally whose winner nobody
    knows. A run rally with no winner, or a replay where gold has a winner, is wrong. `n` is the
    rallies judged.
    """
    skipped = unscored(eval_set, STAGE, _NAMES)
    if skipped is not None:
        return skipped
    games: dict[str, list[GameRatio]] = {m: [] for m in _NAMES}
    for game in rally_games(eval_set):
        judged = _judged(game)
        setup = game.video.setup
        for metric, group, empty in _GROUPS:
            right = [ok for g, ok in judged if group in (None, g)]
            games[metric].append(GameRatio(setup, sum(right), len(right), empty))
        groups = _gold_groups(game)
        settled = sum(g == "settled" for g in groups)
        games[SETTLED_SHARE].append(GameRatio(setup, settled, len(groups), _NO_GOLD_WINNER))
        with_deviations, without_deviations = _by_deviations(game, judged)
        games[WITH_DEVIATIONS].append(with_deviations)
        games[WITHOUT_DEVIATIONS].append(without_deviations)
    return [row for m in _NAMES for row in ratio_rows(eval_set, STAGE, m, games[m])]


def _by_deviations(
    game: RallyGame, judged: Sequence[tuple[Group, bool]]
) -> tuple[GameRatio, GameRatio]:
    """The game's part of the row for games with a rule deviation, then of the row for games
    without one. It counts in one of them at most, and in neither without rally gold."""
    setup = game.video.setup
    if not judged:
        return GameRatio(setup, 0, 0, _NOTHING_JUDGED), GameRatio(setup, 0, 0, _NOTHING_JUDGED)
    every = GameRatio(setup, sum(ok for _, ok in judged), len(judged), _NOTHING_JUDGED)
    deviated = _deviated(game)
    if deviated is None:
        return GameRatio(setup, 0, 0, _NO_LABELS), GameRatio(setup, 0, 0, _NO_LABELS)
    if deviated:
        return every, GameRatio(setup, 0, 0, _ALL_DEVIATED)
    return GameRatio(setup, 0, 0, _NO_DEVIATION), every


def _judged(game: RallyGame) -> list[tuple[Group, bool]]:
    """Each matched rally with a gold winner: its group, and whether the run named that winner
    under the recording's team choice."""
    groups = _groups(game)
    return [
        (
            groups[gold.id],
            run.winner_team is not None and game.teams.team(run.winner_team) == gold.winner_team,
        )
        for gold, run in game.serve_pairs
        if _has_winner(gold)
    ]


def _gold_groups(game: RallyGame) -> list[Group]:
    """The group of every gold rally with a known winner, matched or not."""
    groups = _groups(game)
    return [groups[r.id] for r in game.gold if _has_winner(r)]


def _groups(game: RallyGame) -> dict[str, Group]:
    after = [*game.gold[1:], None]
    return {r.id: _group(r, nxt) for r, nxt in zip(game.gold, after, strict=True)}


def _has_winner(rally: GoldRally) -> bool:
    """A replay has no winner, and nobody knows some gold winners."""
    return not rally.replay and rally.winner_team is not None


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
