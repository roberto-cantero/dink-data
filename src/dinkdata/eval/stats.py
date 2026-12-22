"""The stat rows: accuracy next to the median-count baseline, and coverage (docs/EVAL.md).

Gold stats come from the pipeline's own stat code run on the mapped gold log, so a difference
comes from the events and not from a second implementation. Games pair by time overlap and
players by id, after the recording's one team choice (`dinkdata.eval.teams`). The interval
resamples whole games, each with up to 4 player-games.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import median

from dinkdata.contracts.common import PlayerId
from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.contracts.game_log import Game
from dinkdata.contracts.stats import COUNT_STATS, Depth, LandingMap, Stat, StatName, Stats
from dinkdata.eval.events import unscored
from dinkdata.eval.gold_log import mapped_gold
from dinkdata.eval.load import GOLD_EVENTS, EvalSet, VideoInputs
from dinkdata.eval.match import match_games
from dinkdata.eval.metrics import Better, Metric
from dinkdata.eval.missed import STATS_STAGE
from dinkdata.eval.rallies import team_choices
from dinkdata.eval.ratios import GameRatio, pooled_rows, ratio_rows
from dinkdata.eval.teams import AS_NAMED, TeamChoice
from dinkdata.eval.unfinished import unfinished_games
from dinkdata.stats.compute import STAT_NAMES, compute_stats, unknown_counts

STAGE = "stats"
COVERAGE = "coverage"
ACCURACY: dict[str, Better] = {"off_by_1": "higher", "mean_error": "lower"}
BASELINE: dict[str, Better] = {
    "baseline_off_by_1": "information",
    "baseline_mean_error": "information",
    "beats_baseline": "higher",
}
"""The baseline's own accuracy says nothing about the run, so it gets no verdict."""
JUDGED: list[StatName] = [s for s in STAT_NAMES if s != "landing_map"]
"""The landing map has no count. The bounce position error judges it."""
NO_POSITION: set[StatName] = {"net_errors", "out_errors", "serve_faults"}
"""These come from a rally's end reason and last hit, so gold needs no calibration for them."""
ACCURACY_METRICS: dict[str, Better] = {
    f"{name}_{metric}": better
    for name in JUDGED
    for metric, better in (ACCURACY | (BASELINE if name in COUNT_STATS else {})).items()
}
METRICS = [
    *(Metric(STAGE, m, better=b, gold=(GOLD_EVENTS,)) for m, b in ACCURACY_METRICS.items()),
    *(Metric(COVERAGE, name, better="higher", gold=(GOLD_EVENTS,)) for name in STAT_NAMES),
]

PlayerStats = dict[tuple[PlayerId, StatName], Stat]


@dataclass(frozen=True)
class StatGame:
    """One gold game: its gold stats that have a value, and the stats the run shipped for it."""

    video: VideoInputs
    gold: PlayerStats
    shipped: PlayerStats

    def gold_for(self, name: StatName) -> list[Stat]:
        """The stat for each player gold has a value for."""
        return [stat for (_, stat_name), stat in self.gold.items() if stat_name == name]

    def judged(self, name: StatName) -> list[tuple[Stat, Stat]]:
        """(gold, run) for each player-game that accuracy counts: shipped, and gold has a value."""
        return [
            (gold, self.shipped[key])
            for key, gold in self.gold.items()
            if key[1] == name and key in self.shipped
        ]


@dataclass(frozen=True)
class BaselineGame(GameRatio):
    """A game's errors, player-game by player-game, for the stat and for the baseline."""

    errors: tuple[int, ...] = ()
    baseline: tuple[float, ...] = ()


def score_stats(eval_set: EvalSet) -> list[EvalRow]:
    """Each stat's accuracy, with the baseline's for a count stat, then each stat's coverage."""
    skipped = _unscored(eval_set)
    if skipped is not None:
        return skipped
    games = _stat_games(eval_set.videos, eval_set.run_id, team_choices(eval_set))
    dev = games
    if eval_set.split != "dev":
        # Only gold counts in the baseline, so these videos need no team choice.
        dev = _stat_games(eval_set.baseline_videos, eval_set.run_id, {})
    rows: list[EvalRow] = []
    for name in JUDGED:
        rows += _accuracy_rows(eval_set, name, games)
        if name in COUNT_STATS:
            rows += _baseline_rows(eval_set, name, games, dev)
    for name in STAT_NAMES:
        rows += _coverage_rows(eval_set, name, games)
    return rows


def beats_baseline(errors: Sequence[float], baseline: Sequence[float]) -> bool:
    """Whether a stat beats the baseline on the same player-games: a higher off-by-1 share, or
    the same share and a lower mean error."""
    return (_off_by_1(errors), -sum(errors)) > (_off_by_1(baseline), -sum(baseline))


def unmapped_notes(eval_set: EvalSet) -> list[str]:
    """One note for the report per video whose gold bounces can't be placed on the court."""
    return [
        f"{v.video_id} has event gold but no calibration. "
        "Only its net errors, out errors and serve faults have gold stats."
        for v in [*eval_set.videos, *eval_set.baseline_videos]
        if v.event_gold_spans and v.best_camera is None
    ]


def baseline_notes(eval_set: EvalSet) -> list[str]:
    """How many finished dev gold games the medians rest on, because `--gold-labeller` can
    leave few."""
    if _unscored(eval_set) is not None:
        return []
    on_dev = eval_set.split == "dev"
    videos = eval_set.videos if on_dev else eval_set.baseline_videos
    games = [len(v.event_gold_spans) for v in videos if v.event_gold_spans]
    count = f"{sum(games)} dev gold game{'' if sum(games) == 1 else 's'}"
    recordings = f"{len(games)} recording{'' if len(games) == 1 else 's'}"
    left_out = " Each game's median leaves out its own recording." if on_dev else ""
    return [f"The baseline medians come from {count} in {recordings}.{left_out}"]


def _unscored(eval_set: EvalSet) -> list[EvalRow] | None:
    stats = unscored(eval_set, STAGE, list(ACCURACY_METRICS), STATS_STAGE)
    coverage = unscored(eval_set, COVERAGE, STAT_NAMES, STATS_STAGE)
    return None if stats is None or coverage is None else stats + coverage


def _stat_games(
    videos: Iterable[VideoInputs], run_id: str, choices: Mapping[str, TeamChoice]
) -> list[StatGame]:
    """Every finished gold game of `videos`. A game the run didn't find has nothing shipped.
    Shipped stats carry the player's name under the video's team choice, by video id."""
    games = []
    for video in videos:
        if video.gold_events is None:
            continue
        mapped = mapped_gold(video)
        log = mapped or video.gold_events.data
        gold_stats = compute_stats(log, run_id)
        teams = choices.get(video.video_id, AS_NAMED)
        run_games: list[Game] = [] if video.run.events is None else video.run.events.games
        run_ids = {gold.id: run.id for gold, run in match_games(log.games, run_games)}
        left_out = unfinished_games(log)
        for game in log.games:
            if game.id in left_out:
                continue
            unknown = unknown_counts(game)
            gold = {
                key: stat
                for key, stat in _of_game(gold_stats, game.id).items()
                if _has_value(stat)
                and key not in unknown
                and (mapped is not None or stat.stat in NO_POSITION)
            }
            shipped: PlayerStats = {}
            if video.run.stats is not None and game.id in run_ids:
                found = _of_game(video.run.stats, run_ids[game.id])
                shipped = {
                    (teams.player(player), name): stat
                    for (player, name), stat in found.items()
                    if stat.shipped
                }
            games.append(StatGame(video, gold, shipped))
    return games


def _of_game(stats: Stats, game_id: str) -> PlayerStats:
    return {(s.subject, s.stat): s for s in stats.stats if s.game == game_id}


def _has_value(gold: Stat) -> bool:
    """Whether gold knows the stat. A landing map needs a point. A count with every rally left
    out has confidence 0, and it is unknown, not 0."""
    if isinstance(gold.value, LandingMap):
        return bool(gold.value.serve or gold.value.return_ or gold.value.out_error)
    return gold.value is not None and gold.conf > 0


def _error(gold: Stat, run: Stat) -> int:
    """How far off the run is: the largest difference among the numbers the stat compares."""
    pairs = zip(_numbers(gold), _numbers(run), strict=True)
    return max(abs(a - b) for a, b in pairs)


def _numbers(stat: Stat) -> tuple[int, ...]:
    """A percentage's numerator and denominator, a depth's buckets, or a count's value."""
    if stat.num is not None and stat.den is not None:
        return stat.num, stat.den
    if isinstance(stat.value, Depth):
        return stat.value.deep, stat.value.medium, stat.value.short
    return (_count(stat),)


def _count(stat: Stat) -> int:
    if not isinstance(stat.value, int):
        raise TypeError(f"{stat.game} {stat.subject} {stat.stat} is not a count")
    return stat.value


def _off_by_1(errors: Sequence[float]) -> int:
    return sum(e <= 1 for e in errors)


def _empty(game: StatGame, name: StatName) -> str:
    if not game.gold_for(name):
        return "gold has no value"
    return "the run shipped no player-game that gold has"


def _accuracy_rows(eval_set: EvalSet, name: StatName, games: Sequence[StatGame]) -> list[EvalRow]:
    share, mean = [], []
    for game in games:
        errors = [_error(gold, run) for gold, run in game.judged(name)]
        empty = _empty(game, name)
        share.append(GameRatio(game.video.setup, _off_by_1(errors), len(errors), empty))
        mean.append(GameRatio(game.video.setup, sum(errors), len(errors), empty))
    return [
        *ratio_rows(eval_set, STAGE, f"{name}_off_by_1", share),
        *ratio_rows(eval_set, STAGE, f"{name}_mean_error", mean),
    ]


def _baseline_rows(
    eval_set: EvalSet, name: StatName, games: Sequence[StatGame], dev: Sequence[StatGame]
) -> list[EvalRow]:
    """The baseline's accuracy on the player-games the stat is judged on, and whether the stat
    beats it, as 1 or 0.

    The median is over dev gold without the judged game's recording, whose other games have the
    same players.
    """
    share, mean, beats = [], [], []
    for game in games:
        others = [d for d in dev if d.video.video_id != game.video.video_id]
        counts = [_count(gold) for other in others for gold in other.gold_for(name)]
        judged, baseline, empty = game.judged(name), [], _empty(game, name)
        if counts:
            predicted = median(counts)
            baseline = [abs(predicted - _count(gold)) for gold, _ in judged]
        elif judged:
            empty = "no other dev recording has a finished game with a gold value for the median"
        setup, n = game.video.setup, len(baseline)
        share.append(GameRatio(setup, _off_by_1(baseline), n, empty))
        mean.append(GameRatio(setup, sum(baseline), n, empty))
        errors = tuple(_error(gold, run) for gold, run in judged)
        beats.append(BaselineGame(setup, 0, n, empty, errors=errors, baseline=tuple(baseline)))
    return [
        *ratio_rows(eval_set, STAGE, f"{name}_baseline_off_by_1", share),
        *ratio_rows(eval_set, STAGE, f"{name}_baseline_mean_error", mean),
        *pooled_rows(eval_set, STAGE, f"{name}_beats_baseline", beats, _beats),
    ]


def _beats(games: Sequence[BaselineGame]) -> float:
    errors = [e for g in games for e in g.errors]
    return float(beats_baseline(errors, [e for g in games for e in g.baseline]))


def _coverage_rows(eval_set: EvalSet, name: StatName, games: Sequence[StatGame]) -> list[EvalRow]:
    coverage = []
    for game in games:
        shipped, known = len(game.judged(name)), len(game.gold_for(name))
        coverage.append(GameRatio(game.video.setup, shipped, known, "gold has no value"))
    return ratio_rows(eval_set, COVERAGE, name, coverage)
