"""The highlights rows (docs/EVAL.md, "Highlights rows").

A clip passes when it contains its whole gold rally and ends before the next gold serve. That is
the rule `check_highlights` applies to a clip and its own rally, so eval runs `check_highlights`
on the clip against the gold timeline instead of writing it again.

A clip follows its run rally, which the rally rows have already placed: inside a scored gold
game, outside every gold game, or inside an unfinished gold game that has no rally gold, where it
counts nowhere. Its gold rally is the one gold rally in that game its run rally overlaps in
time, neither of the two pairings of the rally and serve rows, so a run rally whose edges are a
little off still scores its clip. A clip whose run rally overlaps no gold rally of its game, or
more than one, fails. Clips outside every gold game are left out of the share and counted in their
own row.

The winner clip rows ("Winner and ace clip rows") judge the clips with the reason `winner` or `ace`,
only in games with finished full-event gold. An ace is a winner, so `judge_winner` on gold's rally
decides both, and the rows don't check which of the two reasons a clip has. A reel's run id pairs
with a gold person per game, as in the partner identity rows.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from dinkdata.contracts.common import PlayerId
from dinkdata.contracts.eval_rows import EvalRow, Status
from dinkdata.contracts.game_log import EventLog, Rally
from dinkdata.contracts.highlights import Clip, Highlights, Reel, check_highlights
from dinkdata.contracts.rallies import RallyLabels
from dinkdata.eval.gold_log import mapped_gold
from dinkdata.eval.load import GOLD_EVENTS, EvalSet
from dinkdata.eval.metrics import Metric
from dinkdata.eval.missed import Stage, missed_videos, stage_has_run
from dinkdata.eval.partners import pair_ids
from dinkdata.eval.rallies import (
    RALLY_GOLD,
    GoldRally,
    RallyGame,
    RallyVideo,
    rally_videos,
    unscored,
)
from dinkdata.eval.ratios import GameRatio, pooled_rows, ratio_rows
from dinkdata.stats.compute import Item, judge_winner
from dinkdata.stats.shots import counted_rallies

HIGHLIGHTS = "highlights"
WHOLE = "clips_with_whole_rally"
OUTSIDE = "outside_gold_games"
WINNERS_RIGHT = "winner_clips_right"
WINNERS_FOUND = "winners_found"
WINNERS_WHOLE = "winner_clips_with_whole_rally"
WINNER_CLIP_METRICS = [WINNERS_RIGHT, WINNERS_FOUND, WINNERS_WHOLE]
METRICS = [
    Metric(HIGHLIGHTS, WHOLE, better="higher", gold=RALLY_GOLD),
    Metric(HIGHLIGHTS, OUTSIDE, better="information", gold=RALLY_GOLD),
    Metric(HIGHLIGHTS, WINNERS_RIGHT, better="higher", gold=(GOLD_EVENTS,)),
    Metric(HIGHLIGHTS, WINNERS_FOUND, better="information", gold=(GOLD_EVENTS,)),
    Metric(HIGHLIGHTS, WINNERS_WHOLE, better="higher", gold=(GOLD_EVENTS,)),
]
HIGHLIGHTS_STAGE = Stage(
    "highlights.json",
    "gold games",
    lambda v: v.run.highlights is not None,
    lambda v: bool(v.rally_gold_spans),
)


@dataclass(frozen=True)
class _JudgedClip:
    """One clip of a scored gold game."""

    player: PlayerId
    """The run's id for the player whose reel it is in."""
    picked_for_winner: bool
    """Whether the run picked it for a winner or an ace. Gold may disagree."""
    gold: GoldRally | None
    """The one gold rally its run rally overlaps, if there is exactly one."""
    whole: bool
    """Whether it holds that whole rally and ends before the next gold serve."""


_GameClips = tuple[RallyGame, list[_JudgedClip]]
"""A scored gold game and the clips judged in it."""


def score_highlights(eval_set: EvalSet) -> list[EvalRow]:
    """The share of clips in gold games that contain their whole gold rally and end
    before the next gold serve, then the clips outside every gold game, then the winner clip rows.

    `n` is the clips in gold games for the share. The outside count belongs to no gold game, so
    its interval resamples videos and its `n` counts the videos with a highlights.json.
    """
    metrics = [WHOLE, OUTSIDE, *WINNER_CLIP_METRICS]
    if not stage_has_run(eval_set, HIGHLIGHTS_STAGE):
        return _empty_rows(eval_set, metrics, "not_run", "the run has no highlights.json")
    skipped = unscored(eval_set, HIGHLIGHTS, metrics)
    if skipped is not None:
        return skipped
    whole: list[GameRatio] = []
    outside: list[GameRatio] = []
    full_event: list[_GameClips] = []
    for video in rally_videos(eval_set):
        highlights = video.video.run.highlights
        if highlights is None:
            full_event += [(g, []) for g in video.games if g.source == GOLD_EVENTS]
            continue
        judged, out = _judge(video, highlights)
        setup = video.video.setup
        whole += [_whole_ratio(g, j, "no clip is in a gold game") for g, j in judged]
        full_event += [(g, j) for g, j in judged if g.source == GOLD_EVENTS]
        outside.append(GameRatio(setup, out, 1, "", n=1))
    if outside:
        rows = [
            *ratio_rows(eval_set, HIGHLIGHTS, WHOLE, whole),
            *pooled_rows(eval_set, HIGHLIGHTS, OUTSIDE, outside, _total),
        ]
    else:
        reason = "no video with gold games has a highlights.json"
        rows = _empty_rows(eval_set, [WHOLE, OUTSIDE], "not_measured", reason)
    return [*rows, *_winner_clip_rows(eval_set, full_event)]


def _empty_rows(
    eval_set: EvalSet, metrics: Sequence[str], status: Status, reason: str
) -> list[EvalRow]:
    return [eval_set.row(HIGHLIGHTS, m, "all", status=status, reason=reason) for m in metrics]


def _total(games: Sequence[GameRatio]) -> float:
    return sum(g.num for g in games)


def _whole_ratio(game: RallyGame, clips: Sequence[_JudgedClip], empty: str) -> GameRatio:
    return GameRatio(game.video.setup, sum(c.whole for c in clips), len(clips), empty)


def _winner_clip_rows(eval_set: EvalSet, games: Sequence[_GameClips]) -> list[EvalRow]:
    """How many winner and ace clips are right, how many gold winners the reels show as one, and
    how many of those clips hold the whole rally.

    `games` is every game with finished full-event gold. One whose video has no highlights.json has
    no clips, so its winners aren't found. `n` is the clips, and for the found row gold's winners.
    """
    if not _picks_winners(eval_set):
        reason = "the run has no winner or ace clips"
        return _empty_rows(eval_set, WINNER_CLIP_METRICS, "not_measured", reason)
    if not games:
        reason = "no video has a finished full-event gold game"
        return _empty_rows(eval_set, WINNER_CLIP_METRICS, "not_measured", reason)
    right, found, whole = [], [], []
    for game, judged in games:
        setup = game.video.setup
        clips = [c for c in judged if c.picked_for_winner]
        no_clip = "no winner or ace clip is in a game with full-event gold"
        winners = _gold_winners(game)
        verdicts = _verdicts(game, clips, winners)
        known = [ok for _, ok in verdicts if ok is not None]
        empty = "gold can't judge any winner or ace clip" if clips else no_clip
        right.append(GameRatio(setup, sum(known), len(known), empty))
        shown = {c.gold.id for c, ok in verdicts if ok and c.gold is not None}
        real = sum(item.left_out is None for item in winners.values())
        found.append(GameRatio(setup, len(shown), real, "gold has no winner or ace"))
        whole.append(_whole_ratio(game, clips, no_clip))
    return [
        *ratio_rows(eval_set, HIGHLIGHTS, WINNERS_RIGHT, right),
        *ratio_rows(eval_set, HIGHLIGHTS, WINNERS_FOUND, found),
        *ratio_rows(eval_set, HIGHLIGHTS, WINNERS_WHOLE, whole),
    ]


def _picks_winners(eval_set: EvalSet) -> bool:
    """Whether the run has a winner or ace clip on any video, with gold or without."""
    files = [v.run.highlights for v in eval_set.videos if v.run.highlights is not None]
    return any(_picked_for_winner(c) for h in files for reel in h.reels for c in reel.clips)


def _picked_for_winner(clip: Clip) -> bool:
    return "winner" in clip.reasons or "ace" in clip.reasons


def _gold_winners(game: RallyGame) -> dict[str, Item]:
    """`judge_winner`'s item for each gold rally that has one, by rally id. The stats leave out a
    replay, so it has none. Without a calibration gold's bounces have no position, and
    `judge_winner` leaves out the shots that need one."""
    gold = game.video.gold_events
    if gold is None:
        raise ValueError(f"{game.video.video_id} {game.game.id} has no {game.source}")
    log = mapped_gold(game.video) or gold.data
    rallies = [r for g in log.games if g.id == game.game.id for r in counted_rallies(g)]
    return {r.id: item for r in rallies if (item := judge_winner(r)) is not None}


def _verdicts(
    game: RallyGame, clips: Sequence[_JudgedClip], winners: Mapping[str, Item]
) -> list[tuple[_JudgedClip, bool | None]]:
    """Each clip with `_is_right`'s answer, its reel's player paired with a gold person."""
    people = pair_ids(game.serve_pairs)
    return [(c, _is_right(c, people[c.player], winners)) for c in clips]


def _is_right(clip: _JudgedClip, person: PlayerId, winners: Mapping[str, Item]) -> bool | None:
    """Whether gold has a winner by `person` in the clip's gold rally. None when gold can't tell
    whether that person's shot was one."""
    item = None if clip.gold is None else winners.get(clip.gold.id)
    if item is None or person not in item.players:
        return False
    return True if item.left_out is None else None


def _judge(video: RallyVideo, highlights: Highlights) -> tuple[list[_GameClips], int]:
    """The clips of each scored gold game, and how many clips fall outside every gold game. The
    loader has checked that every clip's rally is in the run's events.json."""
    game_of = {r.id: i for i, g in enumerate(video.games) for r in g.run}
    run_of = {r.id: r for g in video.games for r in g.run}
    outside = {r.id for r in video.outside}
    judged: list[list[_JudgedClip]] = [[] for _ in video.games]
    out = 0
    for reel in highlights.reels:
        for clip in reel.clips:
            if clip.rally_id in game_of:
                i = game_of[clip.rally_id]
                gold = _overlapping(run_of[clip.rally_id], video.games[i].gold)
                passed = gold is not None and _whole(highlights, reel, clip, gold, video.games[i])
                judged[i].append(
                    _JudgedClip(reel.player_id, _picked_for_winner(clip), gold, passed)
                )
            elif clip.rally_id in outside:
                out += 1
    return list(zip(video.games, judged, strict=True)), out


def _overlapping(rally: Rally, gold: Sequence[GoldRally]) -> GoldRally | None:
    """The one gold rally `rally` overlaps in time, or None when it overlaps none or several.

    A run rally that overlaps two gold rallies joins them, so its clip shows more than one rally
    and fails even when it holds the whole of one."""
    hits = [g for g in gold if min(rally.end_t, g.end_t) > max(rally.start_t, g.start_t)]
    return hits[0] if len(hits) == 1 else None


def _whole(
    highlights: Highlights, reel: Reel, clip: Clip, gold: GoldRally, game: RallyGame
) -> bool:
    """`check_highlights` on the clip alone, cut from its gold rally in the gold timeline."""
    timeline = _timeline(game)
    cut = clip.model_copy(update={"rally_id": gold.id})
    alone = reel.model_copy(update={"game_id": game.game.id, "clips": [cut]})
    probe = highlights.model_copy(update={"video_id": timeline.video_id, "reels": [alone]})
    return not check_highlights(probe, timeline)


def _timeline(game: RallyGame) -> EventLog | RallyLabels:
    """The gold file the game's rallies come from."""
    gold = game.video.gold_events if game.source == GOLD_EVENTS else game.video.gold_rallies
    if gold is None:
        raise ValueError(f"{game.video.video_id} {game.game.id} has no {game.source}")
    return gold.data


def highlight_notes(eval_set: EvalSet) -> list[str]:
    """The gold videos without a highlights.json, for the report. They add no clips, but once the
    run picks winners, the winners in their full-event gold count as missed. Then the number of
    clips behind the winner clip rows."""
    picks = _picks_winners(eval_set)
    missed = " Its gold winners count as missed." if picks else ""
    notes = [
        f"{v.video_id} has gold games but no highlights.json in the run, so it has no clips "
        f"to score.{missed if v.event_gold_spans else ''}"
        for v in missed_videos(eval_set, HIGHLIGHTS_STAGE)
    ]
    return [*notes, _winner_clip_note(eval_set)] if picks else notes


def _winner_clip_note(eval_set: EvalSet) -> str:
    """How many clips the winner clip rows rest on, and how many of them gold can't judge."""
    answers: list[bool | None] = []
    for video in rally_videos(eval_set):
        if video.video.run.highlights is None:
            continue
        for game, judged in _judge(video, video.video.run.highlights)[0]:
            if game.source == GOLD_EVENTS:
                clips = [c for c in judged if c.picked_for_winner]
                answers += [ok for _, ok in _verdicts(game, clips, _gold_winners(game))]
    return (
        f"Winner and ace clips in games with full-event gold: {len(answers)}. Gold can't judge "
        f"{answers.count(None)} of them, so {WINNERS_RIGHT} leaves those out."
    )
