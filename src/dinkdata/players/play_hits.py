"""The event spotter's files as the hits the rally model reads (#340). Owner: Marti.

The spotter gives the hit probability of every frame, and candidates.parquet with who probably hit
the ball. The model also reads how many sure hits there are and whether they change sides. A hit's
half is where its hitter stands, so it never comes from the ball, which is in the air
(docs/COURT.md).
"""

import numpy as np
import pyarrow as pa

from dinkdata.contracts.tables import column
from dinkdata.court.zones import Half, half
from dinkdata.players.play_inputs import HitsSeen
from dinkdata.players.serve_time import BallSeen
from dinkdata.video.reader import TOLERANCE

SURE_HIT = 0.5
"""A candidate this likely to be a hit is one, and a hitter this likely hit it. Set by hand before
the model read any hits."""
SEEN_S = 0.15
"""A hitter seen farther than this from the hit says nothing about where it came from. Players are
sampled every 0.1 s."""
_PLAYERS = ("p1", "p2", "p3", "p4")


def hits_seen(
    every_frame: pa.Table, candidates: pa.Table, ball: BallSeen, table: pa.Table
) -> HitsSeen:
    """The hits of a whole recording, from the spotter's `frame`, `t` and `p_hit` of every row of
    ball.parquet, its candidates.parquet and the run's players.parquet."""
    frame, t = column(every_frame, "frame"), column(every_frame, "t")
    if not np.array_equal(frame, ball.clock_frame) or np.any(np.abs(t - ball.clock_t) > TOLERANCE):
        raise ValueError("the hits don't have the same frames as ball.parquet")
    sure = column(candidates, "p_hit") >= SURE_HIT
    hit_t = column(candidates, "t")[sure]
    hitters = candidates.column("hitter").filter(pa.array(sure)).to_pylist()
    seen = _Feet(table)
    halves: tuple[Half | None, ...] = tuple(
        _half(seen, who, at) for who, at in zip(hitters, hit_t, strict=True)
    )
    return HitsSeen(t, column(every_frame, "p_hit"), hit_t, halves)


def _half(seen: "_Feet", hitter: list[float] | None, t: float) -> Half | None:
    if hitter is None or max(hitter) < SURE_HIT:
        return None
    return seen.half(_PLAYERS[int(np.argmax(hitter))], t)


class _Feet:
    """Where each of the four players stands over time."""

    def __init__(self, table: pa.Table) -> None:
        rows: dict[str, list[tuple[float, list[float]]]] = {p: [] for p in _PLAYERS}
        columns = (table.column(c).to_pylist() for c in ("t", "player_id", "foot_court"))
        for t, player, foot in zip(*columns, strict=True):
            if player is not None and foot is not None:
                rows[player].append((t, foot))
        self._rows = rows
        self._t = {p: np.array([t for t, _ in r]) for p, r in rows.items()}

    def half(self, player: str, t: float) -> Half | None:
        """The half the player stands in at the sample nearest `t`."""
        times = self._t[player]
        if not len(times):
            return None
        i = int(np.argmin(np.abs(times - t)))
        if abs(times[i] - t) > SEEN_S:
            return None
        x, y = self._rows[player][i][1]
        return half((x, y))
