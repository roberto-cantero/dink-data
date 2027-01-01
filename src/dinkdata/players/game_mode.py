"""Game mode: which stretches of a recording are games (DESIGN 6.6 step 8).

Players warm up, drill and rest before, between and after their games, and the serve detector
finds formations there too. Only serves in a game become rallies, so game mode decides which
formations belong to a game. It reads only the serve formations and their rhythm.

Serves less than `RUN_GAP_S` apart form a run. A game's serves follow each other at the pace
of a rally and the walk back, and the same player rarely serves twice in a row from the same
side, which only a replay or a missed serve allows. So each run gets one label.

A run is a `drill` when less than `MIN_RHYTHM_S` passes from a serve to the next formation at the
median. That counts the formations the detector dropped for coming too close together (#233), but
not the gap from a dropped formation to its own serve, where no rally fits even in a game. A run
with one serve has only those gaps, so there they count.

A run is also a `drill` when at least `REPEAT_SHARE` of its serve pairs repeat the server and
side. Serve practice looks like this. A repeat counts only when both servers are known, because an
unknown server's id is the team's best guess (#187 decision 3). The share is of every pair, so
unknown servers never push a game towards `drill`.

A run that isn't a drill is a `game` when it has at least `MIN_GAME_SERVES` serves. Every other
run is a `warmup`: a few formations while the players warm up.

Every recording holds at least one game. If no run qualifies, the warmup run with the most
serves becomes the game, so a recording whose game the detector mostly missed keeps its
rallies. Drills never do.

A gap of `IDLE_S` or longer with no formation and no rally is `idle`. A formation whose serve was
dropped for having no ball after it (`rallies.mark_no_ball`) doesn't count here. Shorter gaps
between segments get no segment. Telling a drill from a warmup beyond these rules is out of
scope (#190).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

import numpy as np

from dinkdata.contracts.game_log import Game
from dinkdata.contracts.games import Segment, SegmentType
from dinkdata.players.rallies import ServeCall

RUN_GAP_S = 120.0
"""Serves this far apart or farther fall in separate runs. Set on dev (#190) from 90, the first
guess. On one low down-the-line camera the detector found only 9 serves in a 5-minute gold game,
up to 116 s apart, and 90 split that game into warmups. Values from 120 to 179 dropped no serve
inside a gold game. It stays below `GAME_BREAK_S` in `dinkdata.serves.sequence`."""
MIN_GAME_SERVES = 8
"""A run needs this many serves to be a game. A side-out game to 11 has at least 13 serves, and
the detector misses some (K6). With `RUN_GAP_S` at 120, values from 4 to 10 dropped no serve
inside a dev gold game."""
MIN_RHYTHM_S = 8.0
"""When the next formation comes sooner than this after a serve, at the median, there is no time for
a rally, so the run is a drill. Game runs on the 14 cameras that tuned the formation rules have
medians from 12.0 to 22.4 s (#233)."""
REPEAT_SHARE = 0.75
"""A run is a drill when repeats of the server and side between two known servers make up at
least this share of all its serve pairs.
Set on dev (#190) from 0.5, the first guess. Partner swaps (K7) and missed serves make repeats in
real games too: one dev game run reached 0.46."""
IDLE_S = 120.0
"""A gap with no formation and no rally this long or longer is idle. A dropped serve's formation
doesn't count."""
RUN_TAIL_S = 10.0
"""A warmup or drill segment ends this long after its last serve, or just before a game that
starts sooner. A warmup or drill that starts inside an earlier segment starts after it."""
MODE_CONF = 0.5
"""Confidence of a warmup, drill or idle segment: simple rules, not checked against gold."""


@dataclass(frozen=True)
class Run:
    """Serves less than `RUN_GAP_S` apart, with the game mode the rules give them."""

    type: SegmentType
    calls: list[ServeCall]


def _is_drill(calls: Sequence[ServeCall]) -> bool:
    """Whether the time-ordered serves of one run come too fast, or repeat too often, for a game."""
    if len(calls) == 1:
        times = [*calls[0].dropped_t, calls[0].t]
        gaps = [after - before for before, after in zip(times, times[1:], strict=False)]
    else:
        gaps = [
            min((*after.dropped_t, after.t)) - before.t
            for before, after in zip(calls, calls[1:], strict=False)
        ]
    if gaps and median(gaps) < MIN_RHYTHM_S:
        return True
    pairs = list(zip(calls, calls[1:], strict=False))
    if not pairs:
        return False
    repeats = sum(
        after.server == before.server and after.side == before.side
        for before, after in pairs
        if before.server_known and after.server_known
    )
    return repeats >= REPEAT_SHARE * len(pairs)


def label_runs(calls: Sequence[ServeCall]) -> list[Run]:
    """Time-ordered serves cut into runs, each labelled `game`, `warmup` or `drill`."""
    groups: list[list[ServeCall]] = []
    for c in calls:
        if groups and c.t - groups[-1][-1].t < RUN_GAP_S:
            groups[-1].append(c)
        else:
            groups.append([c])
    runs: list[Run] = []
    for group in groups:
        if _is_drill(group):
            runs.append(Run("drill", group))
        else:
            runs.append(Run("game" if len(group) >= MIN_GAME_SERVES else "warmup", group))
    if runs and not any(r.type == "game" for r in runs):
        warmups = [i for i, r in enumerate(runs) if r.type == "warmup"]
        if warmups:
            biggest = max(warmups, key=lambda i: len(runs[i].calls))
            runs[biggest] = Run("game", runs[biggest].calls)
    return runs


def game_calls(runs: Sequence[Run]) -> list[ServeCall]:
    """The serves of every game run, in order. Only these become rallies."""
    return [c for r in runs if r.type == "game" for c in r.calls]


def mode_segments(runs: Sequence[Run], games: Sequence[Game], times: np.ndarray) -> list[Segment]:
    """The game log's segments. Each game is one `game` segment with the game's own span. Each
    warmup or drill run is a segment from its first formation to `RUN_TAIL_S` after its last
    serve. Gaps of `IDLE_S` or longer between them, and at the start and end of the recording,
    are `idle`. `times` is every frame's t, from frames.parquet.

    A game segment's `conf` is the lowest serving-team confidence (`ServeCall.team_conf`) of its
    serves, which the game runs carry. It never takes `serve.conf`, which is the server's
    identity: an unknown server doesn't make the stretch any less a game (#187 gap A). A rally whose
    serving team is unknown doesn't either (#340). When no rally of a game has a known team, only
    the simple rules call it a game, so it gets `MODE_CONF` like the other segments."""
    last = len(times) - 1
    team_conf = {c.t: c.team_conf for c in game_calls(runs) if c.team_known}
    spans: list[tuple[SegmentType, int, int, float]] = []
    for g in games:
        known = [team_conf[r.start_t] for r in g.rallies if r.start_t in team_conf]
        spans.append(("game", g.start_frame, g.end_frame, min(known, default=MODE_CONF)))
    for run in runs:
        if run.type == "game":
            continue
        start = int(np.searchsorted(times, run.calls[0].formation_start_t))
        end = int(np.searchsorted(times, run.calls[-1].t + RUN_TAIL_S, side="right")) - 1
        spans.append((run.type, min(start, last), min(end, last), MODE_CONF))
    spans.sort(key=lambda s: s[1])

    kept: list[tuple[SegmentType, int, int, float]] = []
    for kind, start, end, conf in spans:
        if kept and start <= kept[-1][2]:
            if kind != "game":
                start = kept[-1][2] + 1
            elif kept[-1][0] != "game":
                before = kept.pop()
                if start - 1 > before[1]:
                    kept.append((before[0], before[1], start - 1, before[3]))
        if end > start:
            kept.append((kind, start, end, conf))

    segments: list[Segment] = []
    cursor = -1
    for kind, start, end, conf in [*kept, ("idle", last + 1, last + 1, MODE_CONF)]:
        gap_start, gap_end = cursor + 1, start - 1
        if gap_end > gap_start and times[gap_end] - times[gap_start] >= IDLE_S:
            segments.append(_segment("idle", gap_start, gap_end, MODE_CONF, times))
        if start <= last:
            segments.append(_segment(kind, start, end, conf, times))
            cursor = end
    return segments


def _segment(kind: SegmentType, start: int, end: int, conf: float, times: np.ndarray) -> Segment:
    return Segment(
        type=kind,
        start_frame=start,
        end_frame=end,
        start_t=float(times[start]),
        end_t=float(times[end]),
        conf=conf,
    )
