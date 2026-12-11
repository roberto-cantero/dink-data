"""What a reel draws from players.parquet: the marker's path.

The marker sits under the player's feet, at the foot point in pixels (`players.foot.foot_point`)
of their rows. The rows keep the box and keypoints, so the pixels come back without another
model run. A row whose foot point can't be placed adds nothing. The renderer jumps the marker to
each point and holds it there until the next one, so on any frame the marker is at the last
point at or before it (`marker_at`). Each clip's path starts at the player's last point before
the clip, so the marker is on them from the first frame. Eval's marker check reads the same
path (docs/EVAL.md, "Marker rows").
"""

import bisect
from typing import NamedTuple

import numpy as np
import pyarrow as pa

from dinkdata.contracts.highlights import Reel
from dinkdata.highlights.render import MarkerTrack
from dinkdata.players.foot import foot_point


class PathPoint(NamedTuple):
    """One foot pixel of the player, on a decoded frame."""

    frame: int
    t: float
    x: float
    y: float


def foot_path(table: pa.Table, player_id: str, *, frame_height: int) -> list[PathPoint]:
    """Every foot pixel of `player_id` in time order, from the rows `foot_point` can place."""
    ids = np.array(table.column("player_id").to_pylist(), dtype=object)
    rows = np.flatnonzero(ids == player_id)
    frames = table.column("frame").to_numpy()
    t = table.column("t").to_numpy()
    boxes = table.column("box").to_pylist()
    keypoints = table.column("keypoints").to_pylist()
    conf = table.column("conf").to_numpy()
    path = []
    for r in rows:
        fp = foot_point(boxes[r], np.array(keypoints[r]), float(conf[r]), frame_height)
        if fp is not None:
            path.append(PathPoint(int(frames[r]), float(t[r]), fp.x, fp.y))
    return sorted(path)


def marker_at(path: list[PathPoint], frame: int) -> PathPoint | None:
    """Where the marker is on `frame`: the last point at or before it, or None before the
    first. `path` is in time order, as `foot_path` gives it."""
    i = bisect.bisect_right(path, frame, key=lambda p: p.frame)
    return path[i - 1] if i else None


def marker_tracks(table: pa.Table, reel: Reel, *, frame_height: int) -> dict[str, MarkerTrack]:
    """Each clip's marker path, as (t, x, y) foot pixels. A clip with no point of the player
    before its end gets none."""
    path = foot_path(table, reel.player_id, frame_height=frame_height)
    tracks: dict[str, MarkerTrack] = {}
    for clip in reel.clips:
        before = [p for p in path if p.t < clip.start_t]
        inside = [p for p in path if clip.start_t <= p.t < clip.end_t]
        picked = before[-1:] + inside
        if picked:
            tracks[clip.id] = [(p.t, p.x, p.y) for p in picked]
    return tracks
