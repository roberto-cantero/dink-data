"""Rallies from serves: the games and rallies of the game log (DESIGN 6.6 step 9, 6.9).

A rally starts at a detected serve, at the hit that `serve_time` finds from the ball, or at
the formation's time when no flight leaves the server. It ends when the ball is dead, which the
rule-based version reads from the ball track: the last ball seen before a gap of `BALL_GAP_S`
with no ball. Only real detections count, visible, not interpolated and at least
`REAL_DETECTION_CONF` confident, because a background-subtraction track also finds paddles and
people. The rally never runs past the start of the next serve formation in its game, by which
time the players are walking back. Without a ball track, or with no gap, the rally ends where
the next formation starts. No rally runs longer than `MAX_RALLY_S`, which ends a game's last
rally before the break to the next game.

Gold ends a rally at the deciding moment, and the ball often rolls on in view after it, so this
end is usually late. That is on purpose: the window must hold every event, and the events stage
moves the end back to the deciding event when it finds one.

Times come from the video's frame timestamps, so a rally's frames are looked up, never
computed from a frame rate (ADR 0005).
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from dinkdata.contracts.common import PlayerId, team_of
from dinkdata.contracts.game_log import Game, Rally
from dinkdata.contracts.games import Serve
from dinkdata.players.formation import People, find_serves
from dinkdata.players.serve_time import BallSeen, ServerView, Source, serve_time
from dinkdata.serves.sequence import KNOWN_CONF, SeenServe, rally_winners, split_games

BALL_GAP_S = 1.5
"""Seconds with no ball seen after which the ball counts as dead. Tuned on dev for #188 with
real detections only: 1.0, 2.0 and 3.0 paired fewer rallies within 0.5 s at both ends."""
MAX_RALLY_S = 60.0
"""The longest any rally runs. It ends a game's last rally, which no serve in its game follows."""


@dataclass(frozen=True)
class ServeCall(SeenServe):
    """A detected serve with the player ids the tracks give its server and receiver."""

    frame: int
    receiver: PlayerId | None
    conf: float
    formation_start_t: float
    timed_by: Source = "formation"
    """What put the serve's time: the ball, or the formation alone."""

    @property
    def server_known(self) -> bool:
        """`serve.conf` below `KNOWN_CONF` means the server is unknown."""
        return self.conf >= KNOWN_CONF


def serve_calls(table: pa.Table, ball: BallSeen | None = None) -> list[ServeCall]:
    """Every serve in players.parquet, with the server and receiver its tracks name. A serve's
    confidence is its formation's, times the share of formation frames whose server id agrees.
    A serve whose server has no id is left out, and a receiver on the server's team is unknown.
    Each serve's time comes from `serve_time`, with `ball` when there is a ball track."""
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
            votes = Counter(ids[rows[i][getattr(s, role)]] for i, s in serve.stances)
            player, n = votes.most_common(1)[0]
            return player, n / len(serve.stances)

        server, agree = named("server")
        not_before, previous_end_t = previous_end_t, people[serve.stances[-1][0]].t
        if server is None:
            continue
        receiver, _ = named("receiver")
        if receiver is not None and team_of(receiver) == team_of(server):
            receiver = None
        views = []
        for i, s in serve.stances:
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
                conf=serve.conf * agree,
                formation_start_t=serve.formation_start_t,
                timed_by=when.source,
            )
        )
    return calls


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
    for n, game_calls in enumerate(split_games(list(calls)), start=1):
        winners = rally_winners(game_calls)
        rallies: list[Rally] = []
        followers = [*game_calls[1:], None]
        for r, (call, winner, following) in enumerate(
            zip(game_calls, winners, followers, strict=True), start=1
        ):
            limit = min(call.t + MAX_RALLY_S, last_t)
            if following is not None:
                limit = min(limit, following.formation_start_t)
            end_t = rally_end(call.t, limit, ball_t)
            end_frame = min(int(np.searchsorted(times, end_t + 1e-9)) - 1, len(times) - 1)
            if following is not None:
                end_frame = min(end_frame, following.frame - 1)
            end_frame = max(end_frame, call.frame + 1)
            conf = call.conf if winner.team is None else min(call.conf, winner.conf)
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
