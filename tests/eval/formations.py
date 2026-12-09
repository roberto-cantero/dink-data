"""Synthetic players.parquet tables that show a serve formation before each serve.

The serving team stands back at its baseline. On the receiving team, the receiver stands back
and the partner waits at the kitchen line. Tracks carry no player id, because eval reads only
where people stand, never who the run says they are.
"""

import pyarrow as pa

from dinkdata.contracts.players import KEYPOINTS, PlayerRow, players_table
from dinkdata.court.zones import Half

Point = tuple[float, float]
SERVING: dict[Half, list[Point]] = {
    "near": [(5.0, 43.0), (15.0, 43.0), (5.0, 1.0), (15.0, 15.0)],
    "far": [(5.0, 43.0), (15.0, 29.0), (5.0, 1.0), (15.0, 1.0)],
}
"""Four foot points in feet when the team in that half serves."""
BEFORE_SERVE_S = (0.5, 0.4)
"""Seconds before each serve of the frames written, inside the formation window."""


def formations(*serves: tuple[float, Half | list[Point]]) -> pa.Table:
    """A players table with two frames before each serve `t`. Each serve gives the half whose
    team serves, or the foot points to write instead."""
    rows = []
    for t, shown in sorted(serves, key=lambda s: s[0]):
        points = SERVING[shown] if isinstance(shown, str) else shown
        for before in BEFORE_SERVE_S:
            rows.extend(_frame(t - before, points))
    return players_table(rows)


def _frame(t: float, points: list[Point]) -> list[PlayerRow]:
    frame = round(t * 100)
    return [
        PlayerRow(
            frame=frame,
            t=t,
            player_id=None,
            track_id=track,
            team=None,
            box=(0.0, 0.0, 10.0, 20.0),
            keypoints=[(0.0, 0.0, 0.0)] * KEYPOINTS,
            foot_court=point,
            estimated_foot=False,
            conf=0.9,
            foot_conf=0.9,
        )
        for track, point in enumerate(points, start=1)
    ]
