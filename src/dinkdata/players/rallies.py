"""Rallies from serves: the games and rallies of the game log (DESIGN 6.6 step 9, 6.9)..

A rally starts at a detected serve. It ends when the ball is dead, which the rule-based version
reads from the ball track: the last ball seen before a gap of `BALL_GAP_S` with no ball. It
never runs past the start of the next serve formation, by which time the players are walking
back. Without a ball track the rally ends where the next formation starts. The recording's
last rally ends at most `MAX_RALLY_S` after its serve.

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
from dinkdata.serves.sequence import SeenServe, rally_winners, split_games

BALL_GAP_S = 1.5
"""Seconds with no ball seen after which the ball counts as dead. A first guess, tuned on dev."""
MAX_RALLY_S = 60.0
"""The longest the recording's last rally can run, when no serve follows it."""


@dataclass(frozen=True)
class ServeCall(SeenServe):
    """A detected serve with the player ids the tracks give its server and receiver."""

    frame: int
    receiver: PlayerId | None
    conf: float
    formation_start_t: float


def serve_calls(table: pa.Table) -> list[ServeCall]:
    """Every serve in players.parquet, with the server and receiver its tracks name. A serve's
    confidence is its formation's, times the share of formation frames whose server id agrees.
    A serve whose server has no id is left out, and a receiver on the server's team is unknown."""
    frame = table.column("frame").to_numpy()
    t = table.column("t").to_numpy()
    ids = table.column("player_id").to_pylist()
    feet = table.column("foot_court").to_pylist()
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
    for serve in find_serves(people):

        def named(role: str, serve=serve) -> tuple[PlayerId | None, float]:
            votes = Counter(ids[rows[i][getattr(s, role)]] for i, s in serve.stances)
            player, n = votes.most_common(1)[0]
            return player, n / len(serve.stances)

        server, agree = named("server")
        if server is None:
            continue
        receiver, _ = named("receiver")
        if receiver is not None and team_of(receiver) == team_of(server):
            receiver = None
        calls.append(
            ServeCall(
                t=serve.t,
                server=server,
                side=serve.side,
                half=serve.half,
                frame=serve.frame,
                receiver=receiver,
                conf=serve.conf * agree,
                formation_start_t=serve.formation_start_t,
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
    return float(seen[breaks[0]] if len(breaks) else seen[-1])


def build_games(
    calls: Sequence[ServeCall], times: np.ndarray, ball_t: np.ndarray | None, *, last_t: float
) -> list[Game]:
    """The game log's games from time-ordered serves. `times` is every frame's t, from
    frames.parquet, and `last_t` the time the recording's last rally can run to."""
    games: list[Game] = []
    flat = list(calls)
    following_of = {id(c): after for c, after in zip(flat, [*flat[1:], None], strict=True)}
    for n, game_calls in enumerate(split_games(flat), start=1):
        winners = rally_winners(game_calls)
        rallies: list[Rally] = []
        for r, (call, winner) in enumerate(zip(game_calls, winners, strict=True), start=1):
            following = following_of[id(call)]
            if following is not None:
                limit = following.formation_start_t
            else:
                limit = min(call.t + MAX_RALLY_S, last_t)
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
