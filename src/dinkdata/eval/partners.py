"""The partner-identity rows (docs/EVAL.md, "Partner identity rows").

Rallies match by serve time within 3 s, whatever their ends (`RallyGame.serve_pairs`). Partner
identity is server accuracy over the matched rallies where the run names the server, split by the
half the serving team stands in, near or far, as the M0 serve check splits it
(`dinkdata.players.serve_check`). A serve whose `conf` is below 0.5 has an unknown server: it
doesn't count against accuracy, and its share of the matched rallies is a row of its own (spec
decision 3 on #187).

Run ids pair with gold people per game before scoring (spec decision 7). Each game takes the
one-to-one pairing of the four ids that agrees with the most named serves, so a swap that lasts
a whole game isn't an error, and a switch in the middle of a game is.

Each row is also split by the camera's framing (`dinkdata.court.framing`): whether all four court
corners are in frame for the calibration the run names. Gold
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
from itertools import permutations
from typing import get_args

import numpy as np
import pyarrow as pa

from dinkdata.contracts.common import PlayerId, team_of
from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.court.framing import FRAMINGS, Framing, framing
from dinkdata.court.zones import Half, Point, other_half
from dinkdata.eval.load import EvalSet
from dinkdata.eval.metrics import Metric
from dinkdata.eval.missed import Stage, missed_videos, stage_has_run
from dinkdata.eval.rallies import RALLY_GOLD, RallyGame, RallyPair, rally_games, unscored
from dinkdata.eval.ratios import GameRatio, ratio_rows
from dinkdata.players.serve_check import FORMATION_WINDOW, formation, team_a_half
from dinkdata.players.unknown import KNOWN_CONF

PLAYERS = "players"
NEAR = "partner_identity_near"
FAR = "partner_identity_far"
UNKNOWN_NEAR = "unknown_server_near"
UNKNOWN_FAR = "unknown_server_far"
HALF_METRICS: dict[Half, str] = {"near": NEAR, "far": FAR}
UNKNOWN_METRICS: dict[Half, str] = {"near": UNKNOWN_NEAR, "far": UNKNOWN_FAR}
IDS: tuple[PlayerId, ...] = get_args(PlayerId)


def framed(metric: str, f: Framing) -> str:
    """The metric's name for the games of one framing."""
    return f"{metric}_{f}"


ALL_METRICS = [
    NEAR,
    FAR,
    UNKNOWN_NEAR,
    UNKNOWN_FAR,
    *(framed(m, f) for m in (NEAR, FAR, UNKNOWN_NEAR, UNKNOWN_FAR) for f in FRAMINGS),
]
METRICS = [
    Metric(PLAYERS, m, better="lower" if m.startswith("unknown") else "higher", gold=RALLY_GOLD)
    for m in ALL_METRICS
]
PLAYERS_STAGE = Stage(
    "players.parquet",
    "gold games",
    lambda v: v.run.players is not None,
    lambda v: bool(v.rally_gold_spans) and v.run.events is not None,
)
"""A video without events.json already has the rally note, which covers these rows too."""


def score_partners(eval_set: EvalSet) -> list[EvalRow]:
    """Server accuracy over matched rallies with a named server, and the share of matched
    rallies with an unknown server, whose serving team stood near, then far. Then the same for
    each framing. `n` is the named serves for accuracy and the matched rallies for the share."""
    if not stage_has_run(eval_set, PLAYERS_STAGE):
        reason = "the run has no players.parquet"
        return [
            eval_set.row(PLAYERS, m, "all", status="not_run", reason=reason) for m in ALL_METRICS
        ]
    skipped = unscored(eval_set, PLAYERS, ALL_METRICS)
    if skipped is not None:
        return skipped
    accuracy: dict[Half, list[tuple[Framing | None, GameRatio]]] = {"near": [], "far": []}
    unknown: dict[Half, list[tuple[Framing | None, GameRatio]]] = {"near": [], "far": []}
    split, _ = _split_games(eval_set)
    for game, a_half in split:
        camera = game.video.camera
        game_framing = None if camera is None else framing(camera)
        paired = pair_ids(game.serve_pairs)
        right: dict[Half, list[bool]] = {"near": [], "far": []}
        unnamed: dict[Half, list[bool]] = {"near": [], "far": []}
        for gold, run in game.serve_pairs:
            serving = a_half if team_of(gold.serve.server) == "A" else other_half(a_half)
            named = run.serve.conf >= KNOWN_CONF
            unnamed[serving].append(not named)
            if named:
                right[serving].append(gold.serve.server == paired[run.serve.server])
        setup = game.video.setup
        for half in ("near", "far"):
            empty = f"no matched rally with the serving team {half}"
            unknown[half].append(
                (game_framing, GameRatio(setup, sum(unnamed[half]), len(unnamed[half]), empty))
            )
            judged = right[half]
            if not judged and unnamed[half]:
                empty = f"no matched rally with a named server and the serving team {half}"
            accuracy[half].append((game_framing, GameRatio(setup, sum(judged), len(judged), empty)))
    rows = []
    for half in ("near", "far"):
        rows += _rows(eval_set, HALF_METRICS[half], [g for _, g in accuracy[half]])
        rows += _rows(eval_set, UNKNOWN_METRICS[half], [g for _, g in unknown[half]])
    for f in FRAMINGS:
        for half in ("near", "far"):
            for metric, games in ((HALF_METRICS[half], accuracy), (UNKNOWN_METRICS[half], unknown)):
                mine = [g for g_framing, g in games[half] if g_framing == f]
                rows += _rows(eval_set, framed(metric, f), mine, framing_name=f)
    return rows


def pair_ids(pairs: Sequence[RallyPair]) -> dict[PlayerId, PlayerId]:
    """Each run id's gold person in one game: the one-to-one pairing that agrees with the most
    matched serves whose server the run names. A tie keeps the most ids as they are, so a game
    with no named serve keeps every id."""
    votes: dict[tuple[PlayerId, PlayerId], int] = defaultdict(int)
    for gold, run in pairs:
        if run.serve.conf >= KNOWN_CONF:
            votes[(run.serve.server, gold.serve.server)] += 1

    def fit(order: tuple[PlayerId, ...]) -> tuple[int, int]:
        agree = sum(votes[(run_id, gold_id)] for run_id, gold_id in zip(IDS, order, strict=True))
        kept = sum(run_id == gold_id for run_id, gold_id in zip(IDS, order, strict=True))
        return agree, kept

    best = max(permutations(IDS), key=fit)
    return dict(zip(IDS, best, strict=True))


def _rows(
    eval_set: EvalSet,
    metric: str,
    games: Sequence[GameRatio],
    *,
    framing_name: Framing | None = None,
) -> list[EvalRow]:
    if not games:
        reason = "no gold game has a players.parquet with a serve formation"
        if framing_name is not None:
            reason = f"no such gold game has a calibration with the framing {framing_name}"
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
    split, unsplit = _split_games(eval_set)
    uncalibrated = dict.fromkeys(g.video.video_id for g, _ in split if g.video.camera is None)
    notes += [
        f"{video_id}: the run names no calibration, so the framing rows of partner identity "
        "leave it out."
        for video_id in uncalibrated
    ]
    notes += [
        f"{g.video.video_id} {g.game.id}: no serve formation in players.parquet, so the "
        f"partner-identity rows leave out {_rallies(len(g.serve_pairs))}."
        for g in unsplit
    ]
    return notes


def _rallies(n: int) -> str:
    return f"{n} matched rally" if n == 1 else f"{n} matched rallies"
