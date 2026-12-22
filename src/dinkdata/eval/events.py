"""The hit, bounce and net rows, and the hitter row (docs/EVAL.md).

Run events pair with gold one to one per type, within 2 frames. An unpaired run event is a
false positive inside a gold game's time span. Outside every gold game it is left out and
counted in its own row. A gold video with no events.json in the run is all missed. A gold game
whose labels aren't finished is left out, with the run events inside it.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from dinkdata.contracts.catalog import SETUPS
from dinkdata.contracts.common import PlayerId
from dinkdata.contracts.eval_rows import EvalRow, Status
from dinkdata.contracts.events import Event, Hit
from dinkdata.contracts.game_log import EventLog
from dinkdata.eval.bootstrap import estimate
from dinkdata.eval.gold_log import mapped_gold
from dinkdata.eval.load import GOLD_EVENTS, EvalSet, VideoInputs
from dinkdata.eval.match import TimeSpan, split_by_spans
from dinkdata.eval.metrics import Metric
from dinkdata.eval.missed import EVENTS_STAGE, Stage, stage_has_run
from dinkdata.eval.rallies import team_choices
from dinkdata.eval.ratios import GameRatio, ratio_rows
from dinkdata.eval.unfinished import unfinished_games

MAX_GAP_FRAMES = 2
TYPES = ("hit", "bounce", "net")
EVENT_METRICS = [f"{t}_{m}" for t in TYPES for m in ("precision", "recall", "f1")]
OUTSIDE = "outside_gold_games"
HITTER = "hitter_accuracy"
METRICS = [
    *(Metric("events", m, better="higher", gold=(GOLD_EVENTS,)) for m in EVENT_METRICS),
    Metric("events", OUTSIDE, better="information", gold=(GOLD_EVENTS,)),
    Metric("attribution", HITTER, better="higher", gold=(GOLD_EVENTS,)),
]

Pair = tuple[Event, Event]


def match_events(gold: Sequence[Event], run: Sequence[Event]) -> list[Pair]:
    """Pair gold and run events one to one, per type, at most 2 frames apart by frame index.

    It makes as many pairs as possible, and among those the smallest total gap. Pairs come as
    (gold, run), type by type, in frame order.
    """
    pairs: list[Pair] = []
    for kind in TYPES:
        golds = sorted((e for e in gold if e.type == kind), key=lambda e: e.frame)
        runs = sorted((e for e in run if e.type == kind), key=lambda e: e.frame)
        for some_gold, some_run in _clusters(golds, runs):
            pairs += _assign(some_gold, some_run)
    return pairs


def _clusters(gold: list[Event], run: list[Event]) -> list[tuple[list[Event], list[Event]]]:
    """Split sorted events where neighbours are too far apart to pair, so each part is small."""
    tagged = sorted([(e.frame, 0, e) for e in gold] + [(e.frame, 1, e) for e in run], key=_order)
    clusters: list[tuple[list[Event], list[Event]]] = []
    last = None
    for frame, side, event in tagged:
        if last is None or frame - last > MAX_GAP_FRAMES:
            clusters.append(([], []))
        clusters[-1][side].append(event)
        last = frame
    return clusters


def _order(tagged: tuple[int, int, Event]) -> tuple[int, int]:
    return tagged[0], tagged[1]


def _assign(gold: list[Event], run: list[Event]) -> list[Pair]:
    """The minimum-cost assignment of two sorted lists, by dynamic programming.

    Uncrossing two pairs on a line never widens the larger gap or the total, so some best
    assignment keeps both lists in order. That makes this exact, and it needs no scipy, which
    the core install doesn't have.
    """
    # best[i][j] is (minus the pairs, total gap) of the first i gold and first j run events.
    best = [[(0, 0)] * (len(run) + 1) for _ in range(len(gold) + 1)]
    for i, g in enumerate(gold, 1):
        for j, r in enumerate(run, 1):
            options = [best[i - 1][j], best[i][j - 1]]
            gap = abs(g.frame - r.frame)
            if gap <= MAX_GAP_FRAMES:
                count, total = best[i - 1][j - 1]
                options.append((count - 1, total + gap))
            best[i][j] = min(options)
    pairs: list[Pair] = []
    i, j = len(gold), len(run)
    while i and j:
        if best[i][j] == best[i - 1][j]:
            i -= 1
        elif best[i][j] == best[i][j - 1]:
            j -= 1
        else:
            i, j = i - 1, j - 1
            pairs.append((gold[i], run[j]))
    return pairs[::-1]


@dataclass(frozen=True)
class ScoredGame:
    """One gold game: its gold events, their pairs, and the run events that count in it, which are
    the paired ones and the unpaired ones in its time span."""

    video: VideoInputs
    gold: list[Event]
    run: list[Event]
    pairs: list[Pair]


@dataclass(frozen=True)
class ScoredVideo:
    """A video with a finished gold game. `games` are its finished ones, and `outside` is its
    unpaired run events outside every gold game, finished or not."""

    video: VideoInputs
    games: list[ScoredGame]
    outside: list[Event]


def scored_videos(eval_set: EvalSet) -> list[ScoredVideo]:
    """Every video with a finished gold game, matched game by game.

    Gold bounces are in feet when the video has a calibration. A video with no events.json has
    no run events, so all its gold is missed.
    """
    return [
        _scored_video(v, mapped_gold(v) or v.gold_events.data)
        for v in eval_set.videos
        if v.gold_events is not None and v.event_gold_spans
    ]


def _scored_video(video: VideoInputs, gold: EventLog) -> ScoredVideo:
    """Pair over the whole video, then split the unpaired run events by gold game.

    Pairing comes first because a gold game can start on its first serve or end on its last
    event. The run may put that event a frame outside the game, and it is still a match. An
    unfinished game takes its pairs and the unpaired run events inside it out of the rows.
    """
    run = [] if video.run.events is None else _events(video.run.events)
    pairs = match_events(_events(gold), run)
    paired = {r.id for _, r in pairs}
    unpaired = [e for e in run if e.id not in paired]
    games = []
    left_out = unfinished_games(gold)
    for game in gold.games:
        span = TimeSpan(game.start_t, game.end_t)
        inside, unpaired = split_by_spans(unpaired, [span], lambda e: (e.t, e.t))
        if game.id in left_out:
            continue
        events = [e for r in game.rallies for e in r.events]
        ids = {e.id for e in events}
        own = [(g, r) for g, r in pairs if g.id in ids]
        games.append(ScoredGame(video, events, [r for _, r in own] + inside, own))
    return ScoredVideo(video, games, unpaired)


def _events(log: EventLog) -> list[Event]:
    return [e for g in log.games for r in g.rallies for e in r.events]


def scored_games(eval_set: EvalSet) -> list[ScoredGame]:
    return [g for v in scored_videos(eval_set) for g in v.games]


def unscored(
    eval_set: EvalSet, stage: str, metrics: Sequence[str], needs: Stage = EVENTS_STAGE
) -> list[EvalRow] | None:
    """The rows when no metric on event gold can be scored: no run file, or no finished
    gold game."""
    status: Status
    if not stage_has_run(eval_set, needs):
        status, reason = "not_run", f"the run has no {needs.file}"
    elif not any(v.event_gold_spans for v in eval_set.videos):
        labelled = any(v.gold_events is not None for v in eval_set.videos)
        status = "not_measured"
        reason = (
            "no full-event gold game is finished" if labelled else "no video has full-event gold"
        )
    else:
        return None
    return [eval_set.row(stage, m, "all", status=status, reason=reason) for m in metrics]


def score_events(eval_set: EvalSet) -> list[EvalRow]:
    """Precision, recall and F1 per event type, then the run events outside gold games."""
    skipped = unscored(eval_set, "events", [*EVENT_METRICS, OUTSIDE])
    if skipped is not None:
        return skipped
    videos = scored_videos(eval_set)
    games = [g for v in videos for g in v.games]
    rows = []
    for kind in TYPES:
        precision, recall, f1 = [], [], []
        for g in games:
            setup = g.video.setup
            matched = sum(a.type == kind for a, _ in g.pairs)
            gold = sum(e.type == kind for e in g.gold)
            run = sum(e.type == kind for e in g.run)
            distinct = gold + run - matched
            no_run = f"the run has no {kind} events in gold games"
            no_gold = f"gold has no {kind} events"
            precision.append(GameRatio(setup, matched, run, no_run))
            recall.append(GameRatio(setup, matched, gold, no_gold))
            f1.append(
                GameRatio(setup, 2 * matched, gold + run, f"nobody found {kind} events", distinct)
            )
        rows += ratio_rows(eval_set, "events", f"{kind}_precision", precision)
        rows += ratio_rows(eval_set, "events", f"{kind}_recall", recall)
        rows += ratio_rows(eval_set, "events", f"{kind}_f1", f1)
    return rows + _outside_rows(eval_set, videos)


def _outside_rows(eval_set: EvalSet, videos: Sequence[ScoredVideo]) -> list[EvalRow]:
    """How many unpaired run events fell outside every gold game, over the gold videos the run has.

    These events belong to no gold game, so the interval resamples videos and `n` counts them.
    """
    found = [v for v in videos if v.video.run.events is not None]
    if not found:
        reason = "no video with a finished gold game has an events.json"
        return [eval_set.row("events", OUTSIDE, "all", status="not_measured", reason=reason)]
    rows = []
    for setup in ("all", *SETUPS):
        counts = [len(v.outside) for v in found if setup in ("all", v.video.setup)]
        if counts:
            value, lo, hi = estimate(counts, sum)
            rows.append(
                eval_set.row("events", OUTSIDE, setup, value=value, lo=lo, hi=hi, n=len(counts))
            )
    return rows


def score_attribution(eval_set: EvalSet) -> list[EvalRow]:
    """Hitter accuracy over matched hits whose gold hitter is known, after the recording's one
    team choice. A null hitter is wrong."""
    skipped = unscored(eval_set, "attribution", [HITTER])
    if skipped is not None:
        return skipped
    hitters = []
    choices = team_choices(eval_set)
    for g in scored_games(eval_set):
        teams = choices[g.video.video_id]
        known: list[tuple[PlayerId, PlayerId | None]] = [
            (gold.player, run.player)
            for gold, run in g.pairs
            if isinstance(gold, Hit) and isinstance(run, Hit) and gold.player is not None
        ]
        right = sum(run is not None and teams.player(run) == gold for gold, run in known)
        empty = "no matched hit has a known gold hitter"
        hitters.append(GameRatio(g.video.setup, right, len(known), empty))
    return ratio_rows(eval_set, "attribution", HITTER, hitters)
