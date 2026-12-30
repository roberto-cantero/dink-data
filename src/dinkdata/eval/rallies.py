"""The rally rows and the serve-state rows (docs/EVAL.md, "Rally rows").

Each gold game comes from finished full-event gold when the video has it for that game, and
otherwise from rally gold. Run rallies come from the run's events.json. They pair with gold
rallies in two ways, each over the whole video first, so a run rally that pairs with a gold rally
counts even if it starts a moment before the gold game:

- `rally_pairs`, for the rally rows: the start and the end are both within 0.5 s. An unpaired run
  rally is extra inside a scored gold game, and outside every gold game it is left out and counted
  in its own row. A gold video with no events.json in the run is all missed.
- `serve_pairs`, for the rows that judge a rally's server or winner: the serves are within 3 s,
  whatever the ends are. The recording's one team choice reads them too. An unpaired run rally
  that starts inside a scored gold game is false (`false_rallies`).

`rally_games` is the shared view for the rows over matched rallies, such as rally winners.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from dinkdata.contracts.common import PlayerId, team_of
from dinkdata.contracts.eval_rows import EvalRow, Status
from dinkdata.contracts.game_log import Game, Rally
from dinkdata.contracts.rallies import LabelGame, LabelRally
from dinkdata.eval.load import GOLD_EVENTS, GOLD_RALLIES, EvalSet, GoldKind, VideoInputs
from dinkdata.eval.match import (
    MAX_SERVE_GAP_S,
    TimeSpan,
    match_rallies,
    match_starts,
    overlaps,
    split_by_spans,
    times,
)
from dinkdata.eval.metrics import Metric
from dinkdata.eval.missed import RALLIES_STAGE, stage_has_run
from dinkdata.eval.ratios import GameRatio, pooled_rows, ratio_rows
from dinkdata.eval.teams import AS_NAMED, TeamChoice, choose_teams
from dinkdata.eval.unfinished import unfinished_games

RALLIES = "rallies"
WITHIN = "start_and_end_within_0_5s"
MISSED = "missed_rallies"
EXTRA = "extra_rallies"
OUTSIDE = "outside_gold_games"
SERVE_STATES = "serve_states"
SERVER = "server_accuracy"
SIDE = "side_accuracy"
TEAM = "team_accuracy"
SWAPPED = "swapped_recordings"
RALLY_GOLD: tuple[GoldKind, ...] = (GOLD_EVENTS, GOLD_RALLIES)
METRICS = [
    Metric(RALLIES, WITHIN, better="higher", gold=RALLY_GOLD),
    Metric(RALLIES, MISSED, better="lower", gold=RALLY_GOLD),
    Metric(RALLIES, EXTRA, better="lower", gold=RALLY_GOLD),
    Metric(RALLIES, OUTSIDE, better="information", gold=RALLY_GOLD),
    *(Metric(SERVE_STATES, m, better="higher", gold=RALLY_GOLD) for m in (SERVER, SIDE, TEAM)),
    Metric(SERVE_STATES, SWAPPED, better="information", gold=RALLY_GOLD),
]

GoldRally = Rally | LabelRally
"""A gold rally from full-event gold or from rally gold."""
RallyPair = tuple[GoldRally, Rally]


@dataclass(frozen=True)
class RallyGame:
    """One scored gold game: its gold rallies, their pairs, and the run rallies that count in it."""

    video: VideoInputs
    source: GoldKind
    """Whether the gold rallies come from full-event gold or rally gold."""
    game: Game | LabelGame
    run: list[Rally]
    """The run rallies in `rally_pairs`, and the ones in no pair there that lie in the game's time
    span. The rally rows and the reel rows read them."""
    rally_pairs: list[RallyPair]
    """Start and end both within 0.5 s, for the rally rows."""
    serve_pairs: list[RallyPair]
    """Serves within 3 s, for the rows that judge a rally's server or winner."""
    false: list[Rally]
    """The run rallies in no `serve_pairs` that start inside the game."""
    teams: TeamChoice
    """The recording's team choice, from its `serve_pairs`. It is the same for each game."""

    @property
    def gold(self) -> Sequence[GoldRally]:
        return self.game.rallies


@dataclass(frozen=True)
class RallyVideo:
    """A video with rally or event gold. `outside` is its run rallies outside every gold game that
    are in no `rally_pairs`. One can still be in `serve_pairs`."""

    video: VideoInputs
    games: list[RallyGame]
    outside: list[Rally]
    teams: TeamChoice


def gold_games(video: VideoInputs) -> list[tuple[GoldKind, Game | LabelGame]]:
    """The video's gold games for the rally rows, in time order.

    A finished full-event gold game replaces every rally gold game it overlaps, because its
    rallies have exact frames. An unfinished one gives way to the rally gold of its time, and
    without rally gold it is left out.
    """
    events = [] if video.gold_events is None else video.gold_events.data.games
    left_out = {g.id for g in _unfinished(video)}
    finished = [g for g in events if g.id not in left_out]
    rallies = [] if video.gold_rallies is None else video.gold_rallies.data.games
    chosen: list[tuple[GoldKind, Game | LabelGame]] = []
    chosen.extend(("gold-events", g) for g in finished)
    chosen.extend(("gold-rallies", g) for g in rallies if not any(overlaps(g, e) for e in finished))
    return sorted(chosen, key=lambda c: (c[1].start_t, c[1].end_t))


def rally_videos(eval_set: EvalSet) -> list[RallyVideo]:
    """Every video with rally gold or a finished full-event gold game, matched rally by rally."""
    return [_rally_video(v, eval_set.match_teams) for v in eval_set.videos if v.rally_gold_spans]


def rally_games(eval_set: EvalSet) -> list[RallyGame]:
    """Every scored gold game of every video, for the rows over matched rallies."""
    return [g for v in rally_videos(eval_set) for g in v.games]


def team_choices(eval_set: EvalSet) -> dict[str, TeamChoice]:
    """Each video's team choice, by video id, for the rows that don't read rallies. A video with
    rally gold or a finished full-event gold game has one."""
    return {v.video.video_id: v.teams for v in rally_videos(eval_set)}


def false_rallies(
    games: Sequence[Game | LabelGame], run: Sequence[Rally], serve_pairs: Sequence[RallyPair]
) -> list[list[Rally]]:
    """For each gold game, the run rallies without a pair that start inside it.

    `serve_pairs` pairs the whole video's gold and run serves. A rally's end isn't read, so a
    wrong end can't make a rally false. A rally counts in one game at most.
    """
    paired = {r.id for _, r in serve_pairs}
    unpaired = [r for r in run if r.id not in paired]
    false = []
    for game in games:
        span = TimeSpan(game.start_t, game.end_t)
        inside, unpaired = split_by_spans(unpaired, [span], lambda r: (r.start_t, r.start_t))
        false.append(inside)
    return false


def _rally_video(video: VideoInputs, match_teams: bool) -> RallyVideo:
    """Pair over the whole video, then split the run rallies in no `rally_pairs` by gold game.
    "Unpaired" below means those.

    Event gold and rally gold number their rallies separately, so pairs go to their game by the
    gold rally itself, not by its id. Unpaired run rallies inside a left-out game are dropped, as
    run events are, so they are neither extra nor outside every gold game. Every other unpaired
    run rally is outside, including one in the part of a rally gold game that a full-event gold
    game replaced but didn't cover.
    """
    games = gold_games(video)
    run = [] if video.run.events is None else [r for g in video.run.events.games for r in g.rallies]
    gold = [r for _, g in games for r in g.rallies]
    rally_pairs = match_rallies(gold, run)
    serve_pairs = match_starts(gold, run, MAX_SERVE_GAP_S)
    servers: list[tuple[PlayerId, PlayerId]] = [
        (g.serve.server, r.serve.server) for g, r in serve_pairs
    ]
    teams = choose_teams(servers) if match_teams else AS_NAMED
    paired = {r.id for _, r in rally_pairs}
    unpaired = [r for r in run if r.id not in paired]
    false = false_rallies([g for _, g in games], run, serve_pairs)
    scored = []
    for (source, game), false_in_game in zip(games, false, strict=True):
        inside, unpaired = split_by_spans(unpaired, [TimeSpan(game.start_t, game.end_t)], times)
        in_game = _pairs_in(game, rally_pairs)
        scored.append(
            RallyGame(
                video,
                source,
                game,
                run=[r for _, r in in_game] + inside,
                rally_pairs=in_game,
                serve_pairs=_pairs_in(game, serve_pairs),
                false=false_in_game,
                teams=teams,
            )
        )
    _, outside = split_by_spans(unpaired, _unfinished_spans(video), times)
    return RallyVideo(video, scored, outside, teams)


def _pairs_in(game: Game | LabelGame, pairs: Sequence[RallyPair]) -> list[RallyPair]:
    """The pairs whose gold rally is in `game`."""
    return [(g, r) for g, r in pairs if any(g is rally for rally in game.rallies)]


def _unfinished_spans(video: VideoInputs) -> list[TimeSpan]:
    return [TimeSpan(g.start_t, g.end_t) for g in _unfinished(video)]


def _unfinished(video: VideoInputs) -> list[Game]:
    """The video's full-event gold games whose labels aren't finished."""
    if video.gold_events is None:
        return []
    left_out = set(unfinished_games(video.gold_events.data))
    return [g for g in video.gold_events.data.games if g.id in left_out]


def unscored(eval_set: EvalSet, stage: str, metrics: Sequence[str]) -> list[EvalRow] | None:
    """The rows when nothing can be scored: no events.json in the run, or no gold games. The
    rows over matched rallies of other modules use it too."""
    status: Status
    if not stage_has_run(eval_set, RALLIES_STAGE):
        status, reason = "not_run", "the run has no events.json"
    elif not any(v.rally_gold_spans for v in eval_set.videos):
        status = "not_measured"
        if any(v.gold_events is not None for v in eval_set.videos):
            reason = "no video has rally gold or a finished full-event gold game"
        else:
            reason = "no video has rally gold or full-event gold"
    else:
        return None
    return [eval_set.row(stage, m, "all", status=status, reason=reason) for m in metrics]


def score_rallies(eval_set: EvalSet) -> list[EvalRow]:
    """The share of gold rallies the run found with start and end within 0.5 s, the missed and
    extra rally counts, then the run rallies outside every gold game.

    `n` is the gold rallies for the share and the missed count, and the run rallies inside gold
    games for the extra count. Like precision, the extra count leaves out a game where the run
    found no rally, such as on a video the run skipped.
    """
    skipped = unscored(eval_set, RALLIES, [WITHIN, MISSED, EXTRA, OUTSIDE])
    if skipped is not None:
        return skipped
    videos = rally_videos(eval_set)
    within, missed, extra = [], [], []
    for g in (g for v in videos for g in v.games):
        setup, found, gold = g.video.setup, len(g.rally_pairs), len(g.gold)
        no_gold, no_run = "the gold games have no rallies", "the run has no rallies in gold games"
        within.append(GameRatio(setup, found, gold, no_gold))
        missed.append(GameRatio(setup, gold - found, gold, no_gold))
        extra.append(GameRatio(setup, len(g.run) - found, len(g.run), no_run))
    return [
        *ratio_rows(eval_set, RALLIES, WITHIN, within),
        *pooled_rows(eval_set, RALLIES, MISSED, missed, _total),
        *pooled_rows(eval_set, RALLIES, EXTRA, extra, _total),
        *_outside_rows(eval_set, videos),
    ]


def _total(games: Sequence[GameRatio]) -> float:
    return sum(g.num for g in games)


def _outside_rows(eval_set: EvalSet, videos: Sequence[RallyVideo]) -> list[EvalRow]:
    """How many unpaired run rallies fell outside every gold game, over the gold videos the run
    has. These rallies belong to no gold game, so the interval resamples videos and `n` counts
    the videos."""
    found = [
        GameRatio(v.video.setup, len(v.outside), 1, "", n=1)
        for v in videos
        if v.video.run.events is not None
    ]
    if not found:
        reason = "no video with rally gold has an events.json"
        return [eval_set.row(RALLIES, OUTSIDE, "all", status="not_measured", reason=reason)]
    return pooled_rows(eval_set, RALLIES, OUTSIDE, found, _total)


def score_serve_states(eval_set: EvalSet) -> list[EvalRow]:
    """Server, side and team accuracy over the rallies paired by serve, then how many recordings
    had their teams swapped. Players match by id after the recording's one team choice, so a run
    that swaps two partners gets every serve of theirs wrong."""
    skipped = unscored(eval_set, SERVE_STATES, [SERVER, SIDE, TEAM, SWAPPED])
    if skipped is not None:
        return skipped
    videos = rally_videos(eval_set)
    server, side, team = [], [], []
    empty = "no run rally matched a gold rally"
    for g in (g for v in videos for g in v.games):
        servers: list[tuple[PlayerId, PlayerId]] = [
            (gold.serve.server, g.teams.player(run.serve.server)) for gold, run in g.serve_pairs
        ]
        setup, n = g.video.setup, len(servers)
        same_side = sum(gold.serve.side == run.serve.side for gold, run in g.serve_pairs)
        same_team = sum(team_of(gold) == team_of(run) for gold, run in servers)
        server.append(GameRatio(setup, sum(gold == run for gold, run in servers), n, empty))
        side.append(GameRatio(setup, same_side, n, empty))
        team.append(GameRatio(setup, same_team, n, empty))
    # A recording counts when it has a matched rally to choose from. The interval resamples
    # recordings, because the choice belongs to no single game.
    swapped = [
        GameRatio(v.video.setup, v.teams.swapped, int(v.teams.matched_rallies > 0), empty)
        for v in videos
    ]
    return [
        *ratio_rows(eval_set, SERVE_STATES, SERVER, server),
        *ratio_rows(eval_set, SERVE_STATES, SIDE, side),
        *ratio_rows(eval_set, SERVE_STATES, TEAM, team),
        *pooled_rows(eval_set, SERVE_STATES, SWAPPED, swapped, _total),
    ]


def unfinished_notes(eval_set: EvalSet) -> list[str]:
    """What the rally rows do with each unfinished full-event gold game, for the report."""
    notes = []
    for v in eval_set.videos:
        rallies = [] if v.gold_rallies is None else v.gold_rallies.data.games
        for game in _unfinished(v):
            if any(overlaps(r, game) for r in rallies):
                notes.append(
                    f"{v.video_id} {game.id}: the rally, serve-state and rally-winner rows use its "
                    "rally gold instead."
                )
            else:
                notes.append(
                    f"{v.video_id} {game.id} has no rally gold either, so the rally, serve-state "
                    "and rally-winner rows leave it out too."
                )
    return notes


def swap_notes(eval_set: EvalSet) -> list[str]:
    """The serve counts behind each swapped recording, for the report. A swap that rests on a
    few serves flatters its recording, and the counts show it."""
    return [
        f"{v.video.video_id}: the run's teams A and B are swapped before scoring. The serving "
        f"team matches gold on {v.teams.agree_swapped} of {v.teams.matched_rallies} matched "
        f"rallies with the swap, and on {v.teams.agree_as_named} without it."
        for v in rally_videos(eval_set)
        if v.teams.swapped
    ]
