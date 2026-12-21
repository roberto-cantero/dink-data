"""The game-boundary rows (docs/EVAL.md, "Game-boundary rows").

Gold and run games pair one to one by the largest time overlap. A gold game is right when its
run game's first serve is within 3 s of gold's first serve and the run game's last rally starts
within 3 s of gold's last rally. The rows read serve times only, never rally ends, because a run
rally often ends late (K8). A gold game with no run game is missed.

Gold often covers only some games of a recording, so a run game outside the gold games may be a
real game nobody labelled. Extra games are therefore counted only on fully covered recordings,
where gold leaves at most 3 minutes uncovered at the start, at the end and between gold games.
There every unpaired run game is extra. No row counts games won (ADR 0019).
"""

from collections.abc import Sequence
from dataclasses import dataclass

from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.contracts.game_log import Game
from dinkdata.contracts.rallies import LabelGame
from dinkdata.eval.load import EvalSet, VideoInputs
from dinkdata.eval.match import match_games, overlap_length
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
UNCOVERED_S = 180.0
"""The most a fully covered recording leaves without gold at its start, at its end and between
two gold games."""
_TOLERANCE_S = 1e-9
_NOT_COVERED = "no recording has gold over every game"

GoldGame = Game | LabelGame


@dataclass(frozen=True)
class _Judged:
    """One scored gold game."""

    right: bool
    found: bool
    extras: int | None
    """The extra run games counted in this game, or None on a recording gold doesn't fully
    cover."""


def score_games(eval_set: EvalSet) -> list[EvalRow]:
    """The share of gold games whose boundaries the run found, then the missed and extra game
    counts. `n` is the gold games, for the extra count those of fully covered recordings. Each
    extra game counts in the gold game it overlaps most, or else the nearest, so the interval
    resamples gold games."""
    skipped = unscored(eval_set, STAGE, [RIGHT, MISSED, EXTRA])
    if skipped is not None:
        return skipped
    right: list[GameRatio] = []
    missed: list[GameRatio] = []
    extra: list[GameRatio] = []
    for video in eval_set.videos:
        if not video.rally_gold_spans:
            continue
        for game in _judge(video):
            right.append(GameRatio(video.setup, game.right, 1, ""))
            missed.append(GameRatio(video.setup, not game.found, 1, ""))
            if game.extras is None:
                extra.append(GameRatio(video.setup, 0, 0, _NOT_COVERED))
            else:
                extra.append(GameRatio(video.setup, game.extras, 1, ""))
    return [
        *ratio_rows(eval_set, STAGE, RIGHT, right),
        *pooled_rows(eval_set, STAGE, MISSED, missed, _total),
        *pooled_rows(eval_set, STAGE, EXTRA, extra, _total),
    ]


def game_notes(eval_set: EvalSet) -> list[str]:
    """The recordings the extra-game row leaves out, because gold doesn't cover every game."""
    if unscored(eval_set, STAGE, [EXTRA]) is not None:
        return []
    notes = []
    for video in eval_set.videos:
        if not video.rally_gold_spans:
            continue
        gap = uncovered_s(video)
        if gap is None:
            notes.append(
                f"{video.video_id}: the extra-game row leaves it out, because the catalog has no "
                "length for it."
            )
        elif not _covered(gap):
            notes.append(
                f"{video.video_id}: the extra-game row leaves it out, because gold leaves "
                f"{gap / 60:.0f} minutes uncovered."
            )
    return notes


def uncovered_s(video: VideoInputs) -> float | None:
    """The longest stretch without a scored gold game: before the first, between two, or after
    the last, up to the recording's length. None when the length is unknown."""
    if video.duration_s is None:
        return None
    games = [g for _, g in gold_games(video)]
    edges = [0.0, *(t for g in games for t in (g.start_t, g.end_t)), video.duration_s]
    return max(max(0.0, edges[i + 1] - edges[i]) for i in range(0, len(edges), 2))


def _judge(video: VideoInputs) -> list[_Judged]:
    gold = [g for _, g in gold_games(video)]
    if not gold:
        return []
    run = [] if video.run.events is None else video.run.events.games
    pairs = match_games(gold, run)
    run_of = {id(g): r for g, r in pairs}
    gap = uncovered_s(video)
    covered = gap is not None and _covered(gap)
    extras = {id(g): 0 for g in gold}
    paired = {id(r) for _, r in pairs}
    for game in run:
        if covered and id(game) not in paired:
            extras[id(_closest(gold, game))] += 1
    judged = []
    for g in gold:
        found = run_of.get(id(g))
        judged.append(
            _Judged(
                right=found is not None and _right(g, found),
                found=found is not None,
                extras=extras[id(g)] if covered else None,
            )
        )
    return judged


def _covered(uncovered: float) -> bool:
    return uncovered <= UNCOVERED_S + _TOLERANCE_S


def _closest(gold: Sequence[GoldGame], run: Game) -> GoldGame:
    """The gold game a run game overlaps most, or the nearest one when it overlaps none."""
    return max(gold, key=lambda g: overlap_length(g, run))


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
