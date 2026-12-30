"""Rallies from serves: the games and rallies of the game log (DESIGN 6.6 step 9, 6.9).

A rally starts at a detected serve, at the hit that `serve_time` finds from the ball, or at
the formation's time when no flight leaves the server. It ends when the ball is dead, which the
rule-based version reads from the ball track: the last ball seen before a gap of `BALL_GAP_S`
with no ball, or `REST_LAG_S` after the ball comes to rest (`ball_at_rest`), whichever is first
(#223). Only real detections count, visible, not interpolated and at least `REAL_DETECTION_CONF`
confident, because the tracker sometimes takes a head or a paddle for the ball (K14). The rally
never runs past the start of the next serve formation, by which time the players are walking back.
Without a ball track, or when the ball neither goes missing nor rests, the rally ends where the
next formation starts. No rally runs longer than `MAX_RALLY_S`, which ends a game's last rally in
the break to the next game.

Players also line up as if to serve between rallies. No ball is in play then, so `mark_no_ball`
marks a serve when no ball is seen in the `NO_BALL_S` after it, and `build_games` drops it (#223).

A rally's winner comes from the next serve. When that serve looks missed, because the ball was
played in a long gap before the next one found, the rally keeps its winner with a low `conf`
(`next_serve_looks_missed`, #263).

Gold ends a rally at the deciding moment, and the ball often rolls on in view after it, so this
end is more often late than early. The events stage keeps this end and looks for events only up to
it (#214).

Times come from the video's frame timestamps, so a rally's frames are looked up, never
computed from a frame rate (ADR 0005).
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pyarrow as pa

from dinkdata.contracts.common import PlayerId, Team, team_of
from dinkdata.contracts.game_log import Game, Rally
from dinkdata.contracts.games import KNOWN_SERVER_CONF, Serve
from dinkdata.players.flights import Flight
from dinkdata.players.formation import People, find_serves
from dinkdata.players.serve_check import PARTNER
from dinkdata.players.serve_time import BallSeen, ServerView, Source, serve_time
from dinkdata.players.unknown import UNKNOWN_CONF
from dinkdata.serves.sequence import SeenServe, rally_winners, split_games

BALL_GAP_S = 1.5
"""Seconds with no ball seen after which the ball counts as dead. Tuned on dev for #188 with
real detections only: 1.0, 2.0 and 3.0 paired fewer rallies within 0.5 s at both ends. Tried again
for #304 on the 17 tuning cameras, on the rally labels corrected in December 2026 (K20), over 0.75
to 3.0. 1.75 paired 145 of 775 against 143, but with one camera left out in turn the picks paired
143 too, so it kept its value."""
MAX_RALLY_S = 60.0
"""The longest any rally runs. It ends a game's last rally when the next game starts later."""
REST_S = 1.8
"""A ball that stays in one small place for this long is at rest. Tuned with `REST_LAG_S`."""
REST_REACH = 0.11
"""How small that place is: the ball goes no farther than this up, down or sideways, in picture
heights. In the second before a gold end the ball covers a median 0.25 on low down-the-line cameras,
0.23 on high ones and 0.13 on diagonal ones. In the second after it covers 0.08 to 0.09."""
REST_LAG_S = 0.6
"""A rally ends this long after its ball comes to rest. Tuned with `REST_S` and `REST_REACH` for
#223 on the 14 dev cameras that aren't held out, with the v7 tracker, by the share of clips with the
whole rally. A clip could hold a median of at most 4.8 s before the gold serve and after the gold
end. With one camera left out in turn, all 14 picks were these. `REST_S` and `REST_LAG_S` were tried
again for #304 on the 17 tuning cameras, on the rally labels corrected in December 2026 (K20), over
1.2 to 2.5 and 0 to 1.5. The left-out picks, mostly 1.8 and 1.25, kept fewer clips whole (92.2%
against 92.8%), so both kept their values. 1.6 and 0.2 put the most rally ends within 0.5 s, 291 of
775 against 246, but keep only 90.1% of clips whole."""
NO_BALL_S = 3.0
"""A serve with no ball seen for this long after it counts as false. Tuned for #223 on the 14 dev
cameras that aren't held out, with the v7 tracker, from 2.0, 3.0 and 4.0. Of the serves whose rally
overlaps a gold one, 2.0 dropped 25, 3.0 dropped 11 and 4.0 dropped 9 of 550. Of the false ones
they dropped 29, 26 and 23 of 92."""

DOUBT_GAP_S = 12.0
"""The next serve looks missed when it comes more than this long after the rally's end, with
`DOUBT_FLIGHTS` trips of the ball over the net in between. Tuned for #263 on the 17 tuning cameras,
from 8 to 20 s and 1 to 3 trips. The pick marks the most rallies whose next serve was missed, minus
the others it marks. With one camera left out in turn, 16 of 17 picks were these, and a serve was
missed after 13 of the 17 confident rallies they marked."""
DOUBT_FLIGHTS = 2
"""One trip is often a player sending the ball back to the server."""
DOUBT_CONF = 0.4
"""The most a doubtful winner's rally keeps. Below 0.5, so no stat or reel takes it as sure."""
AFTER_RALLY_S = 0.5
"""A trip that starts this soon after the rally's end is still the rally's own."""


@dataclass(frozen=True)
class ServeCall(SeenServe):
    """A detected serve with the player ids the tracks give its server and receiver."""

    frame: int
    receiver: PlayerId | None
    conf: float
    """Confidence in the server's identity, `serve.conf`. Below 0.5 the server is unknown."""
    team_conf: float
    """Confidence in the serving team. The rally takes it, not `conf` (gap A on #187). 0 when
    nothing shows the team. `conf` is then 0 too, and `server` is only a best guess."""
    formation_start_t: float
    timed_by: Source = "formation"
    """What put the serve's time: the ball, or the formation alone."""
    formation_rows: tuple[tuple[int | None, int | None, int | None, int], ...] = ()
    """players.parquet rows of the server, partner, receiver and receiver's partner in each of
    the formation's frames, for their colours. The row of anyone out of view is None."""
    dropped_t: tuple[float, ...] = ()
    """The times of the formations dropped for this serve, which game mode needs for the pace."""
    no_ball: bool = False
    """Whether no ball was seen in the `NO_BALL_S` after it (`mark_no_ball`)."""

    @property
    def server_known(self) -> bool:
        """`serve.conf` below `KNOWN_SERVER_CONF` means the server is unknown."""
        return self.conf >= KNOWN_SERVER_CONF

    @property
    def team_known(self) -> bool:
        """Only a rally found from play alone can have no sign of who served (`play_rallies`)."""
        return self.team_conf > 0


def serve_calls(
    table: pa.Table, ball: BallSeen | None = None, flights: Sequence[Flight] = ()
) -> list[ServeCall]:
    """Every serve in players.parquet, with the server and receiver its tracks name.

    `team_conf` is the formation's confidence times the share of formation frames whose server
    is named on the serving team. The partner stands in for a server who is out of view in a
    frame, or who has no id. `conf` is the formation's confidence times the share whose server
    id agrees. When the server has no id or is never in view, the partner's partner is the best
    guess and the server is unknown, with `conf` at most `UNKNOWN_CONF`. With a video, the servers
    of a game are then named together from their colours (`dinkdata.players.server_names`). A serve
    whose serving team has no id is left out. A receiver who is never in view, or who is on the
    server's team, is unknown. Each serve's time comes from `serve_time`, with `ball` when there
    is a ball track. A server who is never in view keeps the formation's time. `flights`
    (`flights.find_flights`) tell the serve from a ball bounced before it. Without them, the last
    flight that leaves the server is the serve."""
    frame = table.column("frame").to_numpy()
    t = table.column("t").to_numpy()
    ids = table.column("player_id").to_pylist()
    feet = table.column("foot_court").to_pylist()
    boxes = table.column("box").to_pylist()
    people: list[People] = []
    rows: list[list[int]] = []
    for i in range(len(frame)):
        if feet[i] is None:
            continue
        if not people or people[-1].frame != frame[i]:
            people.append(People(int(frame[i]), float(t[i]), []))
            rows.append([])
        people[-1].feet.append(tuple(feet[i]))  # type: ignore[attr-defined]
        rows[-1].append(i)

    calls: list[ServeCall] = []
    previous_end_t = -np.inf
    for serve in find_serves(people):

        def named(role: str, serve=serve) -> tuple[PlayerId | None, float]:
            seen = [(rows[i], getattr(s, role)) for i, s in serve.stances]
            votes = Counter(ids[r[k]] for r, k in seen if k is not None)
            if not votes:
                return None, 0.0
            player, n = votes.most_common(1)[0]
            return player, n / len(serve.stances)

        def on_team(team: Team, *, by_server: bool, serve=serve) -> float:
            """The share of frames whose serving player is named on `team`: the server, or the
            partner where the server is out of view or `by_server` is false."""
            named_ids = []
            for i, s in serve.stances:
                person = s.server if by_server and s.server is not None else s.partner
                named_ids.append(None if person is None else ids[rows[i][person]])
            return sum(p is not None and team_of(p) == team for p in named_ids) / len(named_ids)

        server, agree = named("server")
        known = server is not None
        not_before, previous_end_t = previous_end_t, people[serve.stances[-1][0]].t
        if server is None:
            partner, _ = named("partner")
            if partner is None:
                continue
            server, agree = PARTNER[partner], 0.0
            team_agree = on_team(team_of(server), by_server=False)
        else:
            team_agree = on_team(team_of(server), by_server=True)
        conf = serve.conf * agree if known else min(serve.conf * agree, UNKNOWN_CONF)
        receiver, _ = named("receiver")
        if receiver is not None and team_of(receiver) == team_of(server):
            receiver = None
        views = []
        for i, s in serve.stances:
            if s.server is None:
                continue
            row = rows[i][s.server]
            views.append(
                ServerView(t=float(t[row]), box=tuple(boxes[row]))  # type: ignore[arg-type]
            )
        when = serve_time(
            views,
            ball,
            start_t=serve.formation_start_t,
            end_t=previous_end_t,
            formation=(serve.frame, serve.t),
            not_before=not_before,
            trips=[f.start_t for f in flights if f.half == serve.half],
        )
        calls.append(
            ServeCall(
                t=when.t,
                server=server,
                side=serve.side,
                half=serve.half,
                frame=when.frame,
                receiver=receiver,
                conf=conf,
                team_conf=serve.conf * team_agree,
                formation_start_t=serve.formation_start_t,
                timed_by=when.source,
                formation_rows=tuple(
                    (
                        None if s.server is None else r[s.server],
                        None if s.partner is None else r[s.partner],
                        None if s.receiver is None else r[s.receiver],
                        r[s.receiver_partner],
                    )
                    for r, s in ((rows[i], s) for i, s in serve.stances)
                ),
                dropped_t=serve.dropped_t,
            )
        )
    return calls


def mark_no_ball(calls: Sequence[ServeCall], ball: BallSeen | None) -> list[ServeCall]:
    """The calls, with `no_ball` set on each one that has no ball in the `NO_BALL_S` after it.
    None is marked without a ball track, or too near its end to see that long."""
    if ball is None or not len(ball.clock_t):
        return list(calls)
    last_t = float(ball.clock_t[-1])
    marked: list[ServeCall] = []
    for call in calls:
        until = call.t + NO_BALL_S + 1e-9
        first = int(np.searchsorted(ball.t, call.t + 1e-9))
        seen = first < len(ball.t) and ball.t[first] <= until
        marked.append(replace(call, no_ball=not seen and until <= last_t))
    return marked


def ball_at_rest(ball: BallSeen, height: int) -> np.ndarray:
    """The sorted times of the sightings from which the ball stays within `REST_REACH` picture
    heights for `REST_S`. Only sightings count, so a ball that goes missing just after one is at
    rest there too. On the tune cameras such rests ended a rally early no more often than others
    (#223). `height` is the picture's, in pixels."""
    until = np.searchsorted(ball.t, ball.t + REST_S + 1e-9)
    rest = [
        max(np.ptp(ball.x[i:j]), np.ptp(ball.y[i:j])) < REST_REACH * height
        for i, j in enumerate(until)
    ]
    return ball.t[np.array(rest, dtype=bool)]


def rally_end(
    start_t: float,
    limit_t: float,
    ball_t: np.ndarray | None,
    rest_t: np.ndarray | None = None,
    *,
    gap: float = BALL_GAP_S,
) -> float:
    """When the rally that starts at `start_t` ends, at the latest `limit_t`. `ball_t` holds the
    sorted times of frames where the ball tracker saw the ball, or None without a ball track.
    `rest_t` holds those from which the ball is at rest (`ball_at_rest`)."""
    if ball_t is None:
        return limit_t
    seen = ball_t[(ball_t > start_t) & (ball_t <= limit_t)]
    if len(seen) == 0:
        return limit_t
    breaks = np.flatnonzero(np.diff(seen) > gap)
    if len(breaks):
        end_t = float(seen[breaks[0]])
    else:
        end_t = float(seen[-1]) if limit_t - seen[-1] > gap else limit_t
    if rest_t is not None:
        first = int(np.searchsorted(rest_t, start_t, side="right"))
        if first < len(rest_t):
            end_t = min(end_t, float(rest_t[first]) + REST_LAG_S)
    return end_t


def next_serve_looks_missed(end_t: float, after: ServeCall, flights: Sequence[Flight]) -> bool:
    """Whether the ball was played between a rally's end and `after`, the next serve found."""
    if after.t - end_t <= DOUBT_GAP_S:
        return False
    since = end_t + AFTER_RALLY_S
    between = [f for f in flights if f.start_t > since and f.cross_t < after.formation_start_t]
    return len(between) >= DOUBT_FLIGHTS


def build_games(
    calls: Sequence[ServeCall],
    times: np.ndarray,
    ball_t: np.ndarray | None,
    rest_t: np.ndarray | None = None,
    *,
    last_t: float,
    flights: Sequence[Flight] | None = None,
) -> list[Game]:
    """The game log's games from time-ordered serves. `times` is every frame's t, from
    frames.parquet, and `last_t` the time the recording's last rally can run to. `ball_t`
    and `rest_t` are as in `rally_end`.

    With `flights` (`flights.find_flights`), a rally whose next serve looks missed keeps its winner,
    and its `conf` drops to at most `DOUBT_CONF`, because that winner comes from the wrong serve.

    Serves marked `no_ball` get no rally. A game whose serves are all marked keeps them, because
    then the tracker lost the ball for the whole game and says nothing about its serves. Dropped
    serves still count for where games split and for the end of the rally before them, because the
    players had lined up again."""
    games: list[Game] = []
    split = split_games(list(calls))
    for n, game_calls in enumerate(split, start=1):
        played = [c for c in game_calls if not c.no_ball] or game_calls
        winners = rally_winners(played)
        rallies: list[Rally] = []
        next_game = split[n][0] if n < len(split) else None  # n counts from 1
        followers = [*game_calls[1:], next_game]
        after = {c.frame: f for c, f in zip(game_calls, followers, strict=True)}
        for r, (call, winner) in enumerate(zip(played, winners, strict=True), start=1):
            following = after[call.frame]
            limit = min(call.t + MAX_RALLY_S, last_t)
            if following is not None:
                limit = min(limit, following.formation_start_t)
            end_t = rally_end(call.t, limit, ball_t, rest_t)
            end_frame = min(int(np.searchsorted(times, end_t + 1e-9)) - 1, len(times) - 1)
            if following is not None:
                end_frame = min(end_frame, following.frame - 1)
            end_frame = max(end_frame, call.frame + 1)
            conf = call.team_conf
            if winner.team is not None:
                conf = min(conf, winner.conf)
                if next_serve_looks_missed(float(times[end_frame]), played[r], flights or ()):
                    conf = min(conf, DOUBT_CONF)
            rallies.append(
                Rally(
                    id=f"g{n}_r{r}",
                    start_t=call.t,
                    end_t=float(times[end_frame]),
                    start_frame=call.frame,
                    end_frame=end_frame,
                    serve=Serve(
                        server=call.server, side=call.side, receiver=call.receiver, conf=call.conf
                    ),
                    winner_team=winner.team,
                    winner_source=winner.source,
                    replay=False,
                    end_reason=None,
                    reviewed=False,
                    conf=conf,
                    events=[],
                )
            )
        games.append(
            Game(
                id=f"g{n}",
                start_frame=rallies[0].start_frame,
                end_frame=rallies[-1].end_frame,
                start_t=rallies[0].start_t,
                end_t=rallies[-1].end_t,
                rallies=rallies,
            )
        )
    return games
