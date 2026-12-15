"""What the events stage reads from players.parquet: wrists near the ball, and each team's half.

Players are sampled about every 0.1 s, so a wrist at a candidate's time is interpolated between
the two samples around it. How near counts as a touch scales with the player's height in the
picture, so it needs no pixel threshold. A team's half comes from its players' feet on the
floor during the rally, because teams change ends between games.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from dinkdata.contracts.common import PlayerId, Team, team_of
from dinkdata.contracts.tables import column
from dinkdata.court.zones import NET_Y, Half

PLAYER_IDS: tuple[PlayerId, ...] = ("p1", "p2", "p3", "p4")
WRISTS = (9, 10)
"""The left and right wrist among the 17 COCO keypoints."""
PLAYER_FT = 5.6
"""A player's box is about as tall as an adult, which sets the picture's feet per pixel there."""
REACH_FT = 3.0
"""A paddle's face is up to about 2 ft past the wrist, and the hit's frame is a guess within a
frame or two, so a ball within this of a wrist is close enough to be hit."""
MAX_SAMPLE_S = 0.15
"""A sample further than this from the time asked about is too old to place a wrist."""


@dataclass(frozen=True)
class _Track:
    t: np.ndarray
    wrists: np.ndarray
    """(N, 2, 2): two wrists, x and y. NaN where not found."""
    feet_per_px: np.ndarray
    foot_y: np.ndarray
    """Court y of the foot point. NaN where it isn't on the floor mapping."""


class Wrists:
    """The four players' wrists and feet over time."""

    def __init__(self, table: pa.Table) -> None:
        players = table.column("player_id").to_pylist()
        keypoints = (
            table.column("keypoints")
            .combine_chunks()
            .flatten()
            .flatten()
            .to_numpy(zero_copy_only=False)
        ).reshape(len(table), 17, 3)
        boxes = table.column("box").combine_chunks().flatten().to_numpy(zero_copy_only=False)
        boxes = boxes.reshape(len(table), 4)
        feet = table.column("foot_court").to_pylist()
        times, conf = column(table, "t"), column(table, "conf")
        rows: dict[str, list[int]] = defaultdict(list)
        best: dict[tuple[str, float], int] = {}
        for i, p in enumerate(players):
            if p is None:
                continue
            key = (p, float(times[i]))
            if key in best and conf[best[key]] >= conf[i]:
                continue
            best[key] = i
        for (p, _), i in sorted(best.items(), key=lambda item: item[1]):
            rows[p].append(i)
        self._tracks: dict[str, _Track] = {}
        for p, idx in rows.items():
            k = np.array(idx)
            wrists = keypoints[k][:, WRISTS, :2].copy()
            wrists[keypoints[k][:, WRISTS, 2] <= 0] = np.nan
            height = boxes[k, 3] - boxes[k, 1]
            foot_y = np.array([np.nan if feet[i] is None else feet[i][1] for i in idx])
            self._tracks[p] = _Track(times[k], wrists, PLAYER_FT / height, foot_y)

    def closeness(self, t: float, xy: np.ndarray) -> np.ndarray:
        """How close each of p1 to p4 has a wrist to the ball at `xy` at time `t`, from 1 at the
        wrist to 0 well past REACH_FT. 0 for a player with no sample near `t`."""
        out = np.zeros(4)
        xy = np.asarray(xy, dtype=float).reshape(2)
        if not np.isfinite(xy).all():
            return out
        for n, p in enumerate(PLAYER_IDS):
            track = self._tracks.get(p)
            if track is None:
                continue
            placed = _at(track, t)
            if placed is None:
                continue
            wrists, feet_per_px = placed
            distance = np.nanmin(np.linalg.norm(wrists - xy, axis=1), initial=np.inf)
            if np.isfinite(distance):
                out[n] = float(np.exp(-((distance * feet_per_px / REACH_FT) ** 2)))
        return out

    def halves(self, start_t: float, end_t: float) -> dict[Team, Half] | None:
        """Each team's half from its players' median foot point during the rally. None when a
        team has no foot point on the floor then, or both teams seem to stand on one half."""
        found: dict[Team, list[float]] = {"A": [], "B": []}
        for p, track in self._tracks.items():
            inside = (track.t >= start_t) & (track.t <= end_t) & np.isfinite(track.foot_y)
            found[team_of(p)] += list(track.foot_y[inside])  # type: ignore[arg-type]
        if not found["A"] or not found["B"]:
            return None
        a: Half = "far" if np.median(found["A"]) < NET_Y else "near"
        b: Half = "far" if np.median(found["B"]) < NET_Y else "near"
        return None if a == b else {"A": a, "B": b}


def _at(track: _Track, t: float) -> tuple[np.ndarray, float] | None:
    """The wrists at `t`, interpolated between the samples around it, and feet per pixel."""
    k = int(np.searchsorted(track.t, t))
    around = [
        i for i in (k - 1, k) if 0 <= i < len(track.t) and abs(track.t[i] - t) <= MAX_SAMPLE_S
    ]
    if not around:
        return None
    if len(around) == 1:
        i = around[0]
        return track.wrists[i], float(track.feet_per_px[i])
    i, j = around
    w = (t - track.t[i]) / (track.t[j] - track.t[i])
    wrists = (1 - w) * track.wrists[i] + w * track.wrists[j]
    missing = np.isnan(wrists).any(axis=1)
    wrists[missing] = np.where(
        np.isnan(track.wrists[i][missing]), track.wrists[j][missing], track.wrists[i][missing]
    )
    return wrists, float((1 - w) * track.feet_per_px[i] + w * track.feet_per_px[j])
