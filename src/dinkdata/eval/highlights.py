"""The highlights rows (docs/EVAL.md, "Highlights rows").

A clip passes when it contains its whole matched gold rally and ends before the next gold
serve. That is the rule `check_highlights` applies to a clip and its own rally, so eval runs
`check_highlights` on the clip against the gold timeline instead of writing it again.

A clip follows its run rally, which the rally rows have already paired and placed: inside a
scored gold game, outside every gold game, or inside an unfinished gold game that has no rally
gold, where it counts nowhere. A clip inside a gold game whose rally has no gold match fails.
Clips outside every gold game are left out of the share and counted in their own row.
"""

from collections.abc import Sequence

from dinkdata.contracts.common import PlayerId
from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.highlights import Clip, Highlights, check_highlights
from dinkdata.contracts.rallies import RallyLabels
from dinkdata.eval.load import GOLD_EVENTS, EvalSet
from dinkdata.eval.metrics import Metric
from dinkdata.eval.missed import Stage, missed_videos, stage_has_run
from dinkdata.eval.rallies import (
    RALLY_GOLD,
    GoldRally,
    RallyGame,
    RallyVideo,
    rally_videos,
    unscored,
)
from dinkdata.eval.ratios import GameRatio, pooled_rows, ratio_rows

HIGHLIGHTS = "highlights"
WHOLE = "clips_with_whole_rally"
OUTSIDE = "outside_gold_games"
METRICS = [
    Metric(HIGHLIGHTS, WHOLE, better="higher", gold=RALLY_GOLD),
    Metric(HIGHLIGHTS, OUTSIDE, better="information", gold=RALLY_GOLD),
]
HIGHLIGHTS_STAGE = Stage(
    "highlights.json",
    "gold games",
    lambda v: v.run.highlights is not None,
    lambda v: bool(v.rally_gold_spans),
)


def score_highlights(eval_set: EvalSet) -> list[EvalRow]:
    """The share of clips in gold games that contain their whole matched gold rally and end
    before the next gold serve, then the clips outside every gold game.

    `n` is the clips in gold games for the share. The outside count belongs to no gold game, so
    its interval resamples videos and its `n` counts the videos with a highlights.json.
    """
    metrics = [WHOLE, OUTSIDE]
    if not stage_has_run(eval_set, HIGHLIGHTS_STAGE):
        reason = "the run has no highlights.json"
        return [
            eval_set.row(HIGHLIGHTS, m, "all", status="not_run", reason=reason) for m in metrics
        ]
    skipped = unscored(eval_set, HIGHLIGHTS, metrics)
    if skipped is not None:
        return skipped
    whole: list[GameRatio] = []
    outside: list[GameRatio] = []
    for video in rally_videos(eval_set):
        highlights = video.video.run.highlights
        if highlights is None:
            continue
        judged, out = _judge(video, highlights)
        setup = video.video.setup
        whole += [GameRatio(setup, sum(j), len(j), "no clip is in a gold game") for j in judged]
        outside.append(GameRatio(setup, out, 1, "", n=1))
    if not outside:
        reason = "no video with gold games has a highlights.json"
        return [
            eval_set.row(HIGHLIGHTS, m, "all", status="not_measured", reason=reason)
            for m in metrics
        ]
    return [
        *ratio_rows(eval_set, HIGHLIGHTS, WHOLE, whole),
        *pooled_rows(eval_set, HIGHLIGHTS, OUTSIDE, outside, _total),
    ]


def _total(games: Sequence[GameRatio]) -> float:
    return sum(g.num for g in games)


def _judge(video: RallyVideo, highlights: Highlights) -> tuple[list[list[bool]], int]:
    """Whether each clip passes, per scored gold game, and how many clips fall outside every
    gold game. The loader has checked that every clip's rally is in the run's events.json."""
    game_of = {r.id: i for i, g in enumerate(video.games) for r in g.run}
    gold_of = {run.id: gold for g in video.games for gold, run in g.pairs}
    outside = {r.id for r in video.outside}
    judged: list[list[bool]] = [[] for _ in video.games]
    out = 0
    for reel in highlights.reels:
        for clip in reel.clips:
            if clip.rally_id in game_of:
                i = game_of[clip.rally_id]
                gold = gold_of.get(clip.rally_id)
                passed = gold is not None and _whole(clip, reel.player_id, gold, video.games[i])
                judged[i].append(passed)
            elif clip.rally_id in outside:
                out += 1
    return judged, out


def _whole(clip: Clip, player: PlayerId, gold: GoldRally, game: RallyGame) -> bool:
    """`check_highlights` on the clip alone, cut from its gold rally in the gold timeline."""
    timeline = _timeline(game)
    cut = clip.model_copy(update={"id": f"{game.game.id}_{player}_c1", "rally_id": gold.id})
    reel = {"game_id": game.game.id, "player_id": player, "clips": [cut], "mp4": None}
    probe = Highlights.model_validate(
        {"schema": "dinkdata.highlights/v2", "video_id": timeline.video_id, "reels": [reel]}
    )
    return not check_highlights(probe, timeline)


def _timeline(game: RallyGame) -> EventLog | RallyLabels:
    """The gold file the game's rallies come from."""
    gold = game.video.gold_events if game.source == GOLD_EVENTS else game.video.gold_rallies
    if gold is None:
        raise ValueError(f"{game.video.video_id} {game.game.id} has no {game.source}")
    return gold.data


def highlight_notes(eval_set: EvalSet) -> list[str]:
    """The gold videos without a highlights.json, for the report. They add no clips."""
    return [
        f"{v.video_id} has gold games but no highlights.json in the run, so it has no clips "
        "to score."
        for v in missed_videos(eval_set, HIGHLIGHTS_STAGE)
    ]
