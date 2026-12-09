"""The partner-identity rows (docs/EVAL.md, "Partner identity rows").

Partner identity is server accuracy over matched rallies, split by the half the serving team
stands in, near or far, as the M0 serve check splits it (`dinkdata.players.serve_check`). Gold
doesn't say which half a team stands in, so each gold game takes it from the serve formations
in the run's players.parquet. Before each gold serve the receiver's partner waits at the
kitchen, so the half with nobody near the net is the serving half. The majority of a game's
serves, each with its gold serving team, gives team A's half for the whole game. The formation
reads only where people stand, never the run's player ids, so a run that swaps partners can't
move a serve to the other half.

A video with no players.parquet, or a game where no serve shows a formation, is left out and
the notes list it.
"""

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import pyarrow as pa

from dinkdata.contracts.common import team_of
from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.court.zones import Half, Point, other_half
from dinkdata.eval.load import EvalSet
from dinkdata.eval.metrics import Metric
from dinkdata.eval.missed import Stage, missed_videos, stage_has_run
from dinkdata.eval.rallies import RALLY_GOLD, RallyGame, rally_games, unscored
from dinkdata.eval.ratios import GameRatio, ratio_rows
from dinkdata.players.serve_check import FORMATION_WINDOW, formation, team_a_half

PLAYERS = "players"
NEAR = "partner_identity_near"
FAR = "partner_identity_far"
HALF_METRICS: dict[Half, str] = {"near": NEAR, "far": FAR}
METRICS = [Metric(PLAYERS, m, better="higher", gold=RALLY_GOLD) for m in (NEAR, FAR)]
PLAYERS_STAGE = Stage(
    "players.parquet",
    "gold games",
    lambda v: v.run.players is not None,
    lambda v: bool(v.rally_gold_spans) and v.run.events is not None,
)
"""A video without events.json already has the rally note, which covers these rows too."""


def score_partners(eval_set: EvalSet) -> list[EvalRow]:
    """Server accuracy over matched rallies whose serving team stood near, then far. `n` is
    those matched rallies."""
    if not stage_has_run(eval_set, PLAYERS_STAGE):
        reason = "the run has no players.parquet"
        return [
            eval_set.row(PLAYERS, m, "all", status="not_run", reason=reason) for m in (NEAR, FAR)
        ]
    skipped = unscored(eval_set, PLAYERS, [NEAR, FAR])
    if skipped is not None:
        return skipped
    games: dict[Half, list[GameRatio]] = {"near": [], "far": []}
    split, _ = _split_games(eval_set)
    for game, a_half in split:
        right: dict[Half, list[bool]] = {"near": [], "far": []}
        for gold, run in game.pairs:
            serving = a_half if team_of(gold.serve.server) == "A" else other_half(a_half)
            right[serving].append(gold.serve.server == run.serve.server)
        for half, judged in right.items():
            empty = f"no matched rally with the serving team {half}"
            games[half].append(GameRatio(game.video.setup, sum(judged), len(judged), empty))
    return [
        row for half, metric in HALF_METRICS.items() for row in _rows(eval_set, metric, games[half])
    ]


def _rows(eval_set: EvalSet, metric: str, games: Sequence[GameRatio]) -> list[EvalRow]:
    if not games:
        reason = "no gold game has a players.parquet with a serve formation"
        return [eval_set.row(PLAYERS, metric, "all", status="not_measured", reason=reason)]
    return ratio_rows(eval_set, PLAYERS, metric, games)


def _split_games(eval_set: EvalSet) -> tuple[list[tuple[RallyGame, Half]], list[RallyGame]]:
    """Each scored gold game whose video has players.parquet, with team A's half in it, then
    the games where no serve shows a formation, which are left out."""
    split, unsplit = [], []
    tracks: dict[str, _Feet] = {}
    for game in rally_games(eval_set):
        players = game.video.run.players
        if players is None:
            continue
        if game.video.video_id not in tracks:
            tracks[game.video.video_id] = _Feet(players)
        feet = tracks[game.video.video_id]
        a_half = _team_a_half(game, feet)
        if a_half is None:
            unsplit.append(game)
        else:
            split.append((game, a_half))
    return split, unsplit


def _team_a_half(game: RallyGame, feet: "_Feet") -> Half | None:
    """Team A's half from every gold serve of the game, matched or not."""
    votes = []
    for rally in game.gold:
        serving = formation(feet.frames(rally.start_t))
        if serving is not None:
            votes.append((team_of(rally.serve.server), serving))
    half, _ = team_a_half(votes)
    return half


class _Feet:
    """A players.parquet table, read in the time windows before serves. Rows are sorted by
    frame and `t` rises with frame, so a window is one slice."""

    def __init__(self, players: pa.Table) -> None:
        self.players = players
        self.t = players.column("t").to_numpy()

    def frames(self, serve_t: float) -> list[list[Point]]:
        """The foot points seen in each frame of the formation window before `serve_t`."""
        lo = int(np.searchsorted(self.t, serve_t + FORMATION_WINDOW[0], side="left"))
        hi = int(np.searchsorted(self.t, serve_t + FORMATION_WINDOW[1], side="right"))
        part = self.players.slice(lo, hi - lo)
        frames: dict[int, list[Point]] = defaultdict(list)
        for frame, foot in zip(
            part.column("frame").to_pylist(), part.column("foot_court").to_pylist(), strict=True
        ):
            if foot is not None:
                frames[frame].append((foot[0], foot[1]))
        return list(frames.values())


def partner_notes(eval_set: EvalSet) -> list[str]:
    """The videos and games the partner-identity rows leave out, for the report."""
    if unscored(eval_set, PLAYERS, []) is not None:
        return []
    notes = [
        f"{v.video_id} has gold games but no players.parquet in the run, so the "
        "partner-identity rows leave it out."
        for v in missed_videos(eval_set, PLAYERS_STAGE)
    ]
    _, unsplit = _split_games(eval_set)
    notes += [
        f"{g.video.video_id} {g.game.id}: no serve formation in players.parquet, so the "
        f"partner-identity rows leave out {_rallies(len(g.pairs))}."
        for g in unsplit
    ]
    return notes


def _rallies(n: int) -> str:
    return f"{n} matched rally" if n == 1 else f"{n} matched rallies"
