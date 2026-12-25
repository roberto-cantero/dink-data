"""Rallies from serves: the games and rallies of the game log (DESIGN 6.6 step 9, 6.9).

A rally starts at a detected serve, at the hit that `serve_time` finds from the ball, or at
the formation's time when no flight leaves the server. It ends when the ball is dead, which the
rule-based version reads from the ball track: the last ball seen before a gap of `BALL_GAP_S`
with no ball. Only real detections count, visible, not interpolated and at least
`REAL_DETECTION_CONF` confident, because the tracker sometimes takes a head or a paddle for the
ball (K14). The rally never runs past the start of the next serve formation, by which time the
players are walking back. Without a ball track, or with no gap, the rally ends where the next
formation starts. No rally runs longer than `MAX_RALLY_S`, which ends a game's last rally in the
break to the next game.

Players also line up as if to serve between rallies. No ball is in play then, so
`drop_without_ball` takes out a serve when no ball is seen in the `NO_BALL_S` after it (#223).

Gold ends a rally at the deciding moment, and the ball often rolls on in view after it, so this
end is usually late. That is on purpose: the window must hold every event. The events stage
keeps this end (#214).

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
from dinkdata.players.formation import People, find_serves
from dinkdata.players.serve_check import PARTNER
from dinkdata.players.serve_time import BallSeen, ServerView, Source, serve_time
from dinkdata.players.unknown import MIN_COLOUR_MARGIN, UNKNOWN_CONF
from dinkdata.serves.sequence import SeenServe, rally_winners, split_games

BALL_GAP_S = 1.5
"""Seconds with no ball seen after which the ball counts as dead. Tuned on dev for #188 with
real detections only: 1.0, 2.0 and 3.0 paired fewer rallies within 0.5 s at both ends."""
MAX_RALLY_S = 60.0
"""The longest any rally runs. It ends a game's last rally when the next game starts later."""
NO_BALL_S = 3.0
"""A serve with no ball seen for this long after it isn't a serve. Tuned for #223 on the 14 dev
cameras that aren't held out, with the v7 tracker. 2.0 also dropped more than twice as many serves
whose rally overlaps a real one, and 4.0 dropped fewer false ones."""


@dataclass(frozen=True)
class ServeCall(SeenServe):
    """A detected serve with the player ids the tracks give its server and receiver."""

    frame: int
    receiver: PlayerId | None
    conf: float
    """Confidence in the server's identity, `serve.conf`. Below 0.5 the server is unknown."""
    team_conf: float
    """Confidence in the serving team. The rally takes it, not `conf` (gap A on #187)."""
    formation_start_t: float
    timed_by: Source = "formation"
    """What put the serve's time: the ball, or the formation alone."""
    formation_rows: tuple[tuple[int | None, int | None, int | None, int], ...] = ()
    """players.parquet rows of the server, partner, receiver and receiver's partner in each of
    the formation's frames, for the colour rule. The row of anyone out of view is None."""
    dropped_t: tuple[float, ...] = ()
    """The times of the formations dropped for this serve, which game mode needs for the pace."""
    stopped_by: "ServeCall | None" = None
    """The serve that `drop_without_ball` took out right after this one. It limits this rally's end
    as a serve does, because the players had stopped playing."""

    @property
    def server_known(self) -> bool:
        """`serve.conf` below `KNOWN_SERVER_CONF` means the server is unknown."""
        return self.conf >= KNOWN_SERVER_CONF


def serve_calls(table: pa.Table, ball: BallSeen | None = None) -> list[ServeCall]:
    """Every serve in players.parquet, with the server and receiver its tracks name.

    `team_conf` is the formation's confidence times the share of formation frames whose server
    is named on the serving team. The partner stands in for a server who is out of view in a
    frame, or who has no id. `conf` is the formation's confidence times the share whose server
    id agrees. When the server has no id or is never in view, the partner's partner is the best
    guess and the server is unknown, with `conf` at most `UNKNOWN_CONF`
    (`dinkdata.players.unknown`). The colour rule comes later (`mark_colour_unknown`). A serve
    whose serving team has no id is left out. A receiver who is never in view, or who is on the
    server's team, is unknown. Each serve's time comes from `serve_time`, with `ball` when there
    is a ball track. A server who is never in view keeps the formation's time."""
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


def mark_colour_unknown(
    calls: Sequence[ServeCall], margins: Sequence[float], *, min_margin: float = MIN_COLOUR_MARGIN
) -> list[ServeCall]:
    """The calls with `conf` capped at `UNKNOWN_CONF` where the server's colour margin
    (`unknown.colour_margins`) is below `min_margin`, or isn't a number. `team_conf` stays."""
    return [
        c if m >= min_margin else replace(c, conf=min(c.conf, UNKNOWN_CONF))
        for c, m in zip(calls, margins, strict=True)
    ]


def drop_without_ball(
    calls: Sequence[ServeCall], ball: BallSeen | None, *, within: float = NO_BALL_S
) -> list[ServeCall]:
    """The time-ordered calls without those that have no ball in the `within` seconds after them.

    The serve before a dropped one keeps the dropped formation as its limit (`stopped_by`), so
    its rally ends where it did. A serve too near the end of the recording to see that long is
    kept. Every serve is kept without a ball track, or when none has a ball after it, because
    then the tracker failed and says nothing about the serves."""
    if ball is None or not len(ball.clock_t):
        return list(calls)
    last_t = float(ball.clock_t[-1])
    kept: list[ServeCall] = []
    any_ball = False
    for call in calls:
        until = call.t + within + 1e-9
        first = int(np.searchsorted(ball.t, call.t + 1e-9))
        seen = first < len(ball.t) and ball.t[first] <= until
        any_ball = any_ball or seen
        if seen or until > last_t:
            kept.append(call)
        elif kept and kept[-1].stopped_by is None:
            kept[-1] = replace(kept[-1], stopped_by=call)
    return kept if any_ball else list(calls)


def rally_end(
    start_t: float, limit_t: float, ball_t: np.ndarray | None, *, gap: float = BALL_GAP_S
) -> float:
    """When the rally that starts at `start_t` ends, at the latest `limit_t`. `ball_t` holds the
    sorted times of frames where the ball tracker saw the ball, or None without a ball track."""
    if ball_t is None:
        return limit_t
    seen = ball_t[(ball_t > start_t) & (ball_t <= limit_t)]
    if len(seen) == 0:
        return limit_t
    breaks = np.flatnonzero(np.diff(seen) > gap)
    if len(breaks):
        return float(seen[breaks[0]])
    return float(seen[-1]) if limit_t - seen[-1] > gap else limit_t


def build_games(
    calls: Sequence[ServeCall], times: np.ndarray, ball_t: np.ndarray | None, *, last_t: float
) -> list[Game]:
    """The game log's games from time-ordered serves. `times` is every frame's t, from
    frames.parquet, and `last_t` the time the recording's last rally can run to."""
    games: list[Game] = []
    split = split_games(list(calls))
    for n, game_calls in enumerate(split, start=1):
        winners = rally_winners(game_calls)
        rallies: list[Rally] = []
        next_game = split[n][0] if n < len(split) else None  # n counts from 1
        followers = [*game_calls[1:], next_game]
        for r, (call, winner, following) in enumerate(
            zip(game_calls, winners, followers, strict=True), start=1
        ):
            limit = min(call.t + MAX_RALLY_S, last_t)
            following = call.stopped_by or following
            if following is not None:
                limit = min(limit, following.formation_start_t)
            end_t = rally_end(call.t, limit, ball_t)
            end_frame = min(int(np.searchsorted(times, end_t + 1e-9)) - 1, len(times) - 1)
            if following is not None:
                end_frame = min(end_frame, following.frame - 1)
            end_frame = max(end_frame, call.frame + 1)
            conf = call.team_conf if winner.team is None else min(call.team_conf, winner.conf)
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
