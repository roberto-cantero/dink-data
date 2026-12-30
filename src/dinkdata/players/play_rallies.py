"""From the moments a rally is on to the serves that start rallies (#340). Owner: Marti.

The rally model gives every moment a probability that a rally is on (`play_inputs`). `stretches`
turns those into stretches of play, and `play_serves` into serves, for one run that game mode
already calls a game:

- A stretch whose start fits a line-up is that line-up's rally, with the serve as `serve_calls`
  found it.
- A stretch with no line-up still is a rally. It starts at its first hit or trip over the net, and
  its server is unknown. Its team comes from the half that hit or trip leaves, when the players who
  are seen stand as for a serve from there. Otherwise the team is unknown too, and `team_conf` is 0
  (`ServeCall.team_known`).
- A line-up with no play after it gives no rally. It still ends the rally before it, as a serve with
  no ball does, because the players had lined up again.
- A line-up in the middle of a stretch is neither. Play went on through it, so it is left out.

The first and the last serve of the run stay as they are, and play is only read between them. Silver
can't teach the model what warm-up looks like (`play_examples`), so it can't judge what comes before
or after. A stretch whose first trip is already another line-up's serve adds nothing.
`rallies.rally_end` still ends every rally.
"""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from dinkdata.contracts.common import Team
from dinkdata.contracts.games import KNOWN_SERVER_CONF
from dinkdata.court.zones import CENTRE_X, Half
from dinkdata.players.ball_serves import (
    READY_S,
    FeetAndIds,
    PeopleByFrame,
    likely_server,
    lined_up,
    serve_from,
)
from dinkdata.players.flights import Flight
from dinkdata.players.play_inputs import HitsSeen
from dinkdata.players.rallies import ServeCall
from dinkdata.players.serve_check import formation
from dinkdata.players.serve_time import BallSeen
from dinkdata.players.unknown import UNKNOWN_CONF

MIN_STRETCH_S = 0.5
"""A shorter stretch is a flicker. The shortest rallies missed on silver last 1.2 to 1.7 s."""
FITS_S = 3.0
"""A line-up fits a stretch when its serve is this close to the stretch's start. The eval calls a
rally found at the same distance (`eval.match.MAX_SERVE_GAP_S`)."""
EARLY_S = 1.0
"""A stretch's first hit or trip can come this long before it. The model isn't taught the moments
beside a start, so a stretch can begin a little late."""

Span = tuple[float, float]


def stretches(t: np.ndarray, p: np.ndarray, *, at_least: float, join_s: float) -> list[Span]:
    """The stretches of the moments `t` where the probability `p` is `at_least` that much. Two with
    less than `join_s` between them are one. What is then still under `MIN_STRETCH_S` is dropped."""
    on = np.concatenate([[False], p >= at_least, [False]])
    starts, ends = np.flatnonzero(~on[:-1] & on[1:]), np.flatnonzero(on[:-1] & ~on[1:]) - 1
    joined: list[Span] = []
    for start, end in zip(t[starts].tolist(), t[ends].tolist(), strict=True):
        if joined and start - joined[-1][1] < join_s - 1e-6:
            joined[-1] = (joined[-1][0], end)
        else:
            joined.append((start, end))
    return [(start, end) for start, end in joined if end - start >= MIN_STRETCH_S - 1e-6]


def play_serves(
    calls: Sequence[ServeCall],
    play: Sequence[Span],
    flights: Sequence[Flight],
    ball: BallSeen,
    people: PeopleByFrame,
    hits: HitsSeen | None = None,
) -> list[ServeCall]:
    """One game run's serves, in time order, as its stretches of play show them. A run whose serves
    all have no ball keeps them, because the tracker then lost the ball and shows no play."""
    if len(calls) < 2 or all(c.no_ball for c in calls):
        return list(calls)
    first, last = calls[0], calls[-1]
    fits = _fit(calls, play)
    serves: list[ServeCall] = [first]
    for i, call in enumerate(calls[1:-1], start=1):
        if i in fits:
            serves.append(replace(call, no_ball=False))
        elif not any(start < call.t <= end for start, end in play):
            serves.append(replace(call, no_ball=True))
    serves.append(last)

    ends: dict[float, float] = {}
    taken = set(fits.values())
    previous_end = -np.inf
    for k, (start, end) in enumerate(play):
        after, previous_end = previous_end, end
        if k in taken or not first.t < start < last.t:
            continue
        serve = _serve(
            max(start - EARLY_S, after), (start, end), flights, hits, ball, people, calls
        )
        if first.t < serve.t < last.t and serve.frame not in {c.frame for c in serves}:
            serves.append(serve)
            ends[serve.t] = end
    serves.sort(key=lambda c: c.t)
    return [
        _after(serve, ends.get(before.t), before) if before is not None else serve
        for before, serve in zip([None, *serves], serves, strict=False)
    ]


def _fit(calls: Sequence[ServeCall], play: Sequence[Span]) -> dict[int, int]:
    """Which stretch each line-up starts, one to one, the closest first."""
    close = sorted(
        (abs(call.t - start), i, k)
        for i, call in enumerate(calls)
        for k, (start, _) in enumerate(play)
        if abs(call.t - start) <= FITS_S + 1e-9
    )
    fits: dict[int, int] = {}
    for _, i, k in close:
        if i not in fits and k not in fits.values():
            fits[i] = k
    return fits


def _after(serve: ServeCall, play_end: float | None, before: ServeCall) -> ServeCall:
    """The serve after one found from play. Its line-up can begin before that rally does, and would
    end it before it started. It then ends the rally where the play stops."""
    if play_end is None or serve.formation_start_t > before.t:
        return serve
    return replace(serve, formation_start_t=min(play_end, serve.t))


def _serve(
    earliest: float,
    span: Span,
    flights: Sequence[Flight],
    hits: HitsSeen | None,
    ball: BallSeen,
    people: PeopleByFrame,
    calls: Sequence[ServeCall],
) -> ServeCall:
    """The serve of a stretch that no line-up starts."""
    trip = next((f for f in flights if earliest < f.start_t <= span[1]), None)
    hit_t, hit_half = _first_hit(hits, earliest, span[1])
    at = min((t for t in (hit_t, trip and trip.start_t) if t is not None), default=span[0])
    half, x = hit_half, CENTRE_X
    if trip is not None and trip.start_t - at <= EARLY_S:
        half, x = trip.half, trip.x
    frames = people.around(at)
    guess: Half = half or formation(feet for feet, _ in frames) or "near"
    serve = serve_from(Flight(at, at, guess, x), frames, ball)
    if serve is None:
        serve = _nobody_named(at, guess, frames, ball, calls)
    known = half is not None and lined_up(frames, half) and serve.team_conf >= KNOWN_SERVER_CONF
    return serve if known else replace(serve, team_conf=0.0)


def _first_hit(
    hits: HitsSeen | None, earliest: float, latest: float
) -> tuple[float | None, Half | None]:
    if hits is not None:
        i = int(np.searchsorted(hits.hit_t, earliest, side="right"))
        if i < len(hits.hit_t) and hits.hit_t[i] <= latest:
            return float(hits.hit_t[i]), hits.hit_half[i]
    return None, None


def _nobody_named(
    at: float, half: Half, frames: list[FeetAndIds], ball: BallSeen, calls: Sequence[ServeCall]
) -> ServeCall:
    """A guess for a rally around which nobody has an id. The teams stand where the closest serve
    had them."""
    closest = min(calls, key=lambda c: abs(c.t - at))
    team: Team = "A" if closest.team_a_half == half else "B"
    frame, t = ball.frame_at(at)
    return ServeCall(
        t=t,
        server=likely_server(frames, half, "right", team),
        side="right",
        half=half,
        frame=frame,
        receiver=None,
        conf=UNKNOWN_CONF,
        team_conf=0.0,
        formation_start_t=at - READY_S,
        timed_by="ball",
    )
