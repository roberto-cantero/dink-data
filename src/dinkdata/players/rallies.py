"""Rallies from serves: the games and rallies of the game log (DESIGN 6.6 step 9, 6.9).

A rally starts at a detected serve. It ends when the ball is dead, which the rule-based version
reads from the ball track: the last ball seen before a gap of `BALL_GAP_S` with no ball. Only
detected rows count, not interpolated ones, and only above `BALL_CONF_FLOOR`, because a
background-subtraction track also finds paddles and people. The rally never runs past the start
of the next serve formation in its game, by which time the players are walking back. Without a
ball track, or with no gap, the rally ends where the next formation starts. No rally runs
longer than `MAX_RALLY_S`, which ends a game's last rally before the break to the next game.

Gold ends a rally at the deciding moment, and the ball often rolls on in view after it, so this
end is usually late. That is on purpose: the window must hold every event, and the events stage
moves the end back to the deciding event when it finds one.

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
from dinkdata.contracts.games import Serve
from dinkdata.players.formation import People, find_serves
from dinkdata.players.serve_check import PARTNER
from dinkdata.players.unknown import (
    MIN_CLEAR_SHARE,
    MIN_COLOUR_MARGIN,
    UNKNOWN_CONF,
    clearly_seen,
)
from dinkdata.serves.sequence import SeenServe, rally_winners, split_games

BALL_GAP_S = 1.5
"""Seconds with no ball seen after which the ball counts as dead. A first guess, to be tuned on
train or dev."""
BALL_CONF_FLOOR = 0.5
"""Ball rows below this confidence don't count for the rally end. A stand-in until the ball stage's
`REAL_DETECTION_CONF`, tuned on train ball labels (#155), replaces it."""
MAX_RALLY_S = 60.0
"""The longest any rally runs. It ends a game's last rally, which no serve in its game follows."""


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
    formation_rows: tuple[tuple[int, int, int, int], ...] = ()
    """players.parquet rows of the server, partner, receiver and receiver's partner in each of
    the formation's frames, for the colour rule."""


def serve_calls(table: pa.Table, *, frame_size: tuple[int, int]) -> list[ServeCall]:
    """Every serve in players.parquet, with the server and receiver its tracks name.

    `team_conf` is the formation's confidence times the share of formation frames whose server
    or, when the server has no id, partner is named on the serving team. `conf` is the
    formation's confidence times the share whose server id agrees, capped at `UNKNOWN_CONF` when
    the server is unknown (`dinkdata.players.unknown`): the server has no id, so the partner's
    partner is the best guess, or fewer than `MIN_CLEAR_SHARE` of the frames show the server
    clearly. A serve whose serving team has no id is left out, and a receiver on the server's
    team is unknown. `frame_size` is the video's (width, height)."""
    frame = table.column("frame").to_numpy()
    t = table.column("t").to_numpy()
    ids = table.column("player_id").to_pylist()
    feet = table.column("foot_court").to_pylist()
    boxes = table.column("box").to_pylist()
    estimated = table.column("estimated_foot").to_pylist()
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

        def on_team(role: str, team: Team, serve=serve) -> float:
            rows_ = [rows[i][getattr(s, role)] for i, s in serve.stances]
            return sum(ids[r] is not None and team_of(ids[r]) == team for r in rows_) / len(rows_)

        server, agree = named("server")
        known = server is not None
        if server is None:
            partner, _ = named("partner")
            if partner is None:
                continue
            server, agree = PARTNER[partner], 0.0
            team_agree = on_team("partner", team_of(server))
        else:
            team_agree = on_team("server", team_of(server))
        clear = [
            clearly_seen(boxes[r], estimated[r], frame_size)
            for r in (rows[i][s.server] for i, s in serve.stances)
        ]
        known = known and sum(clear) / len(clear) >= MIN_CLEAR_SHARE
        conf = serve.conf * agree if known else min(serve.conf * agree, UNKNOWN_CONF)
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
                conf=conf,
                team_conf=serve.conf * team_agree,
                formation_start_t=serve.formation_start_t,
                formation_rows=tuple(
                    (r[s.server], r[s.partner], r[s.receiver], r[s.receiver_partner])
                    for r, s in ((rows[i], s) for i, s in serve.stances)
                ),
            )
        )
    return calls


def mark_colour_unknown(
    calls: Sequence[ServeCall], margins: Sequence[float], *, min_margin: float = MIN_COLOUR_MARGIN
) -> list[ServeCall]:
    """The calls with `conf` capped at `UNKNOWN_CONF` where the server's colour margin
    (`unknown.colour_margins`) is below `min_margin`. `team_conf` stays."""
    return [
        replace(c, conf=min(c.conf, UNKNOWN_CONF)) if m < min_margin else c
        for c, m in zip(calls, margins, strict=True)
    ]


def ball_times(ball: pa.Table, *, conf_floor: float = BALL_CONF_FLOOR) -> np.ndarray:
    """The sorted times of ball.parquet rows where the tracker detected the ball: visible, not
    interpolated, and at least `conf_floor` confident."""
    visible = ball.column("visible").to_numpy(zero_copy_only=False)
    interpolated = ball.column("interpolated").to_numpy(zero_copy_only=False)
    conf = ball.column("conf").to_numpy()
    keep = visible & ~interpolated & (conf >= conf_floor)
    return np.sort(ball.column("t").to_numpy()[keep])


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
