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
class Pair:
    """Two partners in the pictures where the run saw both."""

    t: np.ndarray
    """(N,)"""
    xy: np.ndarray
    """(N, 2, 2): the middle of the bottom edge of each one's box, in pixels."""
    height: np.ndarray
    """(N,): their mean height in the picture, which gives a distance in `xy` its scale."""


@dataclass(frozen=True)
class _Track:
    t: np.ndarray
    wrists: np.ndarray
    """(N, 2, 2): two wrists, x and y. NaN where not found."""
    feet_per_px: np.ndarray
    foot_y: np.ndarray
    """Court y of the foot point. NaN where it isn't on the floor mapping."""
    box_foot: np.ndarray
    """(N, 2): the middle of the box's bottom edge."""


@dataclass(frozen=True)
class BesideBall:
    """Each of p1 to p4 beside the ball, as (N, 4) arrays. NaN where a player wasn't seen."""

    distance_ft: np.ndarray
    """From the nearer wrist to the ball in the picture, in feet at the player's depth."""
    speed_ft_s: np.ndarray
    """That wrist's speed between the samples around the time."""
    foot_y: np.ndarray
    """The player's court y."""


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
            box_foot = np.column_stack([(boxes[k, 0] + boxes[k, 2]) / 2, boxes[k, 3]])
            self._tracks[p] = _Track(times[k], wrists, PLAYER_FT / height, foot_y, box_foot)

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
            near = _at(track, np.array([t]))
            distance = np.nanmin(np.linalg.norm(near.wrists[0] - xy, axis=1), initial=np.inf)
            feet_per_px = float(near.feet_per_px[0])
            if np.isfinite(distance):
                out[n] = float(np.exp(-((distance * feet_per_px / REACH_FT) ** 2)))
        return out

    def beside(self, times: np.ndarray, xy: np.ndarray) -> "BesideBall":
        """Each player's nearer wrist to the ball at `xy`, (N, 2), at each of `times`."""
        shape = (len(times), len(PLAYER_IDS))
        distance, speed, foot_y = (np.full(shape, np.nan) for _ in range(3))
        for n, p in enumerate(PLAYER_IDS):
            track = self._tracks.get(p)
            if track is None:
                continue
            near = _at(track, times)
            away = np.linalg.norm(near.wrists - xy[:, None], axis=2)
            nearer = np.argmin(np.where(np.isfinite(away), away, np.inf), axis=1)[:, None]
            distance[:, n] = np.take_along_axis(away, nearer, axis=1)[:, 0] * near.feet_per_px
            speed[:, n] = np.take_along_axis(near.speed, nearer, axis=1)[:, 0] * near.feet_per_px
            foot_y[:, n] = near.foot_y
        return BesideBall(distance, speed, foot_y)

    def pairs(self) -> dict[Team, Pair]:
        """The partners of each team, where both were seen."""
        found: dict[Team, Pair] = {}
        teams: tuple[Team, Team] = ("A", "B")
        for team in teams:
            both = [self._tracks.get(p) for p in PLAYER_IDS if team_of(p) == team]
            a, b = both
            if a is None or b is None:
                continue
            t, i, j = np.intersect1d(a.t, b.t, return_indices=True)
            height = PLAYER_FT * (1 / a.feet_per_px[i] + 1 / b.feet_per_px[j]) / 2
            found[team] = Pair(t, np.stack([a.box_foot[i], b.box_foot[j]], axis=1), height)
        return found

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


@dataclass(frozen=True)
class _Near:
    """A track at N times."""

    wrists: np.ndarray
    """(N, 2, 2), interpolated between the samples around each time. NaN without one."""
    speed: np.ndarray
    """(N, 2): each wrist's speed in pixels a second. NaN without a sample on both sides."""
    feet_per_px: np.ndarray
    foot_y: np.ndarray
    """From the nearer sample."""


def _at(track: _Track, times: np.ndarray) -> _Near:
    after = np.searchsorted(track.t, times)
    last = len(track.t) - 1
    i, j = np.clip(after - 1, 0, last), np.clip(after, 0, last)
    has_i = (after > 0) & (np.abs(track.t[i] - times) <= MAX_SAMPLE_S)
    has_j = (after <= last) & (np.abs(track.t[j] - times) <= MAX_SAMPLE_S)
    i, j = np.where(has_i, i, j), np.where(has_j, j, i)
    apart = track.t[j] - track.t[i]
    both = has_i & has_j
    gap = np.where(both, apart, 1.0)
    w = np.where(both, (times - track.t[i]) / gap, 0.0)
    a, b = track.wrists[i], track.wrists[j]
    wrists = (1 - w)[:, None, None] * a + w[:, None, None] * b
    missing = np.isnan(wrists).any(axis=2, keepdims=True)
    wrists = np.where(missing, np.where(np.isnan(a), b, a), wrists)
    speed = np.linalg.norm(b - a, axis=2) / gap[:, None]
    speed[~both] = np.nan
    feet_per_px = (1 - w) * track.feet_per_px[i] + w * track.feet_per_px[j]
    foot_y = np.where(w < 0.5, track.foot_y[i], track.foot_y[j])
    none = ~(has_i | has_j)
    wrists[none] = np.nan
    foot_y[none] = np.nan
    return _Near(wrists, speed, feet_per_px, foot_y)
