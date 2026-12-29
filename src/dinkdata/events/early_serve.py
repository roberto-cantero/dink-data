"""The serve just before a rally's start (DESIGN 6.8, #322). Owner: Robby.

The rallies stage often starts a rally a little after the real serve (K6). The decoder then takes
the return as the serve and gives every shot to the wrong team. So the spotter also judges the
frames just before each start, and a clear serve there becomes the rally's start. The decoder takes
the first likely hit as the serve, so that serve is then the rally's first event.

A start that is already right stays: it doesn't move when a likelier serve comes just after it.
The settings were picked on the 10 silver games, with each camera left out of its spotter's
training (#322).

The search goes back by time, never by a count of frames, and never into the rally before it, in
this game or the last one. A game that starts with its first rally starts earlier with it, and so
does its segment.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from dinkdata.contracts.common import team_of
from dinkdata.contracts.game_log import EventLog, Rally
from dinkdata.contracts.games import Segment
from dinkdata.events.candidate import Candidate
from dinkdata.events.decode import MIN_P
from dinkdata.events.trained import Span
from dinkdata.events.wrists import PLAYER_IDS


@dataclass(frozen=True)
class ServeSearch:
    """How far back to look, and what counts as a clear serve."""

    look_back_s: float = 1.0
    """Seconds before the rally's start. 0 leaves every start alone."""
    min_p: float = MIN_P
    """The least hit probability of a clear serve. Below the decoder's MIN_P the decoder could
    skip the serve that moved the start."""


SEARCH = ServeSearch()


def search_spans(log: EventLog, times: np.ndarray, search: ServeSearch) -> list[Span]:
    """The frames to judge for each rally: the rally, and the search before its start. `times` is
    every frame's t."""
    spans = []
    before = -1
    for rally in _rallies(log):
        back = int(np.searchsorted(times, rally.start_t - search.look_back_s))
        first = min(max(back, before + 1), rally.start_frame)
        spans.append((first, rally.end_frame))
        before = rally.end_frame
    return spans


def move_starts(
    log: EventLog, candidates: Sequence[Candidate], times: np.ndarray, search: ServeSearch
) -> EventLog:
    """`log` with each rally's start at the clear serve before it, where there is one."""
    spans = iter(search_spans(log, times, search))
    segments = list(log.segments)
    games = []
    for game in log.games:
        rallies = []
        for rally in game.rallies:
            first, _ = next(spans)
            serve = _clear_serve(rally, candidates, first, search)
            if serve is not None:
                start = {"start_frame": serve.frame, "start_t": serve.t}
                rally = rally.model_copy(update=start)
            rallies.append(rally)
        update: dict = {"rallies": rallies}
        if rallies and rallies[0].start_frame < game.start_frame:
            update |= {"start_frame": rallies[0].start_frame, "start_t": rallies[0].start_t}
            segments = _start_segment(segments, game.start_frame, rallies[0], times)
        games.append(game.model_copy(update=update))
    return log.model_copy(update={"games": games, "segments": segments})


def _rallies(log: EventLog) -> list[Rally]:
    return [r for g in log.games for r in g.rallies]


def _clear_serve(
    rally: Rally, candidates: Sequence[Candidate], first: int, search: ServeSearch
) -> Candidate | None:
    """The likeliest clear serve from frame `first` up to the rally's start, or the later of two
    that are as likely. None when a likelier one comes as soon after the start, because the start
    is then already at the serve or before it."""
    last_t = rally.start_t + search.look_back_s
    hits = [
        c
        for c in candidates
        if first <= c.frame <= rally.end_frame
        and c.t <= last_t
        and c.p_hit >= search.min_p
        and _by_serving_team(c, rally)
    ]
    before = [c for c in hits if c.frame < rally.start_frame]
    serve = max(before, key=lambda c: (c.p_hit, c.frame), default=None)
    if serve is None or any(c.p_hit > serve.p_hit for c in hits):
        return None
    return serve


def _by_serving_team(c: Candidate, rally: Rally) -> bool:
    """Whether the serving team is at least as likely to have hit it. True when nobody was seen,
    because the camera often cuts off the server."""
    if c.hitter is None:
        return True
    serving = team_of(rally.serve.server)
    share = sum(p for p, i in zip(c.hitter, PLAYER_IDS, strict=True) if team_of(i) == serving)
    return share >= 0.5


def _start_segment(
    segments: Sequence[Segment], old_start: int, rally: Rally, times: np.ndarray
) -> list[Segment]:
    """The segments once the game that started at `old_start` starts with `rally`. The segment
    before it ends sooner, or goes when nothing of it is left."""
    start = rally.start_frame
    moved = []
    for s in segments:
        if s.type == "game" and s.start_frame == old_start:
            s = s.model_copy(update={"start_frame": start, "start_t": rally.start_t})
        elif s.start_frame < old_start and s.end_frame >= start:
            if s.start_frame >= start - 1:
                continue
            s = s.model_copy(update={"end_frame": start - 1, "end_t": float(times[start - 1])})
        moved.append(s)
    return moved
