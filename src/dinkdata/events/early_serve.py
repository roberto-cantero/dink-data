"""The serve just before a rally's start (DESIGN 6.8, #322). Owner: Robby.

The rallies stage often starts a rally a little after the real serve (K6). The decoder then takes
the return as the serve and gives every shot to the wrong team. So the spotter also judges the
frames just before each start, and a clear serve there becomes the rally's start. The decoder takes
the first likely hit as the serve, so that serve is then the rally's first event.

A start doesn't move when the serving team has a likelier hit just after it, because the rally then
already holds its serve. The settings were picked on the 10 silver games, with each camera left out
of its spotter's training (#322).

The search goes back by time, never by a count of frames. It never enters the rally before it, in
this game or the last one, and leaves MERGE_FRAMES free after it, so the two never share a
candidate. A rally whose start stays keeps the candidates of its own frames, as if nobody had looked
before it. A game that starts with its first rally starts earlier with it, and so does its segment.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from dinkdata.contracts.common import team_of
from dinkdata.contracts.game_log import EventLog, Rally
from dinkdata.contracts.games import Segment
from dinkdata.events.candidate import MERGE_FRAMES, Candidate
from dinkdata.events.decode import MIN_P
from dinkdata.events.trained import Span
from dinkdata.events.wrists import PLAYER_IDS


@dataclass(frozen=True)
class ServeSearch:
    """How far back to look, and what counts as a clear serve."""

    look_back_s: float = 1.0
    """Seconds before the rally's start. 0 leaves every start alone."""
    min_p: float = MIN_P
    """The least hit probability of a clear serve. It was picked with the greedy decoder,
    which could skip a serve below its MIN_P after the start had moved to it."""


SEARCH = ServeSearch()

Spot = Callable[[Sequence[Span]], list[Candidate]]
"""Finds the candidates in stretches of frames."""


def start_at_serves(
    log: EventLog, spot: Spot, times: np.ndarray, search: ServeSearch
) -> tuple[EventLog, list[Candidate]]:
    """`log` with each rally's start at the clear serve before it, where there is one, and every
    rally's candidates in frame order. `times` is every frame's t."""
    rallies = [r for g in log.games for r in g.rallies]
    own = [(r.start_frame, r.end_frame) for r in rallies]
    wide = _search_spans(rallies, times, search)
    inside = spot(own)
    # Judged apart from `inside`: a hit just before the start can hide a weaker one just after it.
    early = spot(wide) if wide != own else inside

    moved: dict[str, Rally] = {}
    candidates: list[Candidate] = []
    for rally, (first, last) in zip(rallies, wide, strict=True):
        before = [c for c in early if first <= c.frame < rally.start_frame]
        after = [c for c in inside if rally.start_frame <= c.frame <= last]
        serve = _clear_serve(rally, before, after, search)
        if serve is None:
            candidates += after
        else:
            start = {"start_frame": serve.frame, "start_t": serve.t}
            moved[rally.id] = rally.model_copy(update=start)
            candidates += [c for c in early if first <= c.frame <= last]
    return _with_starts(log, moved, times), candidates


def _search_spans(rallies: Sequence[Rally], times: np.ndarray, search: ServeSearch) -> list[Span]:
    """The frames to judge for each rally: the search before its start, and the rally."""
    spans = []
    free = 0
    for rally in rallies:
        back = int(np.searchsorted(times, rally.start_t - search.look_back_s))
        spans.append((min(max(back, free), rally.start_frame), rally.end_frame))
        free = rally.end_frame + 1 + MERGE_FRAMES
    return spans


def _clear_serve(
    rally: Rally, before: Sequence[Candidate], after: Sequence[Candidate], search: ServeSearch
) -> Candidate | None:
    """The likeliest clear serve in `before`, or the later of two that are as likely. None when a
    likelier one in `after` comes as soon after the start."""
    serves = [c for c in before if c.p_hit >= search.min_p and _by_serving_team(c, rally)]
    serve = max(serves, key=lambda c: (c.p_hit, c.frame), default=None)
    if serve is None:
        return None
    last_t = rally.start_t + search.look_back_s
    likelier = any(
        c.p_hit > serve.p_hit and c.t <= last_t and _by_serving_team(c, rally) for c in after
    )
    return None if likelier else serve


def _with_starts(log: EventLog, moved: Mapping[str, Rally], times: np.ndarray) -> EventLog:
    """`log` with the rallies in `moved`, by id, and the starts of their games and segments."""
    segments = list(log.segments)
    games = []
    for game in log.games:
        rallies = [moved.get(r.id, r) for r in game.rallies]
        update: dict = {"rallies": rallies}
        if rallies and rallies[0].start_frame < game.start_frame:
            update |= {"start_frame": rallies[0].start_frame, "start_t": rallies[0].start_t}
            segments = _start_segment(segments, game.start_frame, rallies[0], times)
        games.append(game.model_copy(update=update))
    return log.model_copy(update={"games": games, "segments": segments})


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
    before it ends sooner, or goes when nothing of it is left. A game segment that already starts
    before its game stays as it is."""
    start = rally.start_frame
    moved = []
    for s in segments:
        if s.type == "game" and s.start_frame == old_start:
            s = s.model_copy(update={"start_frame": start, "start_t": rally.start_t})
        elif s.type != "game" and s.start_frame < old_start and s.end_frame >= start:
            if s.start_frame >= start - 1:
                continue
            s = s.model_copy(update={"end_frame": start - 1, "end_t": float(times[start - 1])})
        moved.append(s)
    return moved
