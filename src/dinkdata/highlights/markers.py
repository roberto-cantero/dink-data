"""What a reel draws from players.parquet: the marker's path.

The marker sits under the player's feet, at the foot point in pixels (`players.foot.foot_point`)
of their rows in each clip. The rows keep the box and keypoints, so the pixels come back without
another model run. A path starts at the player's last row before the clip, so the marker is on
them from the first frame.
"""

import numpy as np
import pyarrow as pa

from dinkdata.contracts.highlights import Reel
from dinkdata.highlights.render import MarkerTrack
from dinkdata.players.foot import foot_point


def marker_tracks(table: pa.Table, reel: Reel, *, frame_height: int) -> dict[str, MarkerTrack]:
    """Each clip's marker path, as (t, x, y) foot pixels. A clip with no row of the player
    before its end gets none."""
    ids = np.array(table.column("player_id").to_pylist(), dtype=object)
    rows = np.flatnonzero(ids == reel.player_id)
    t = table.column("t").to_numpy()[rows]
    boxes = table.column("box").to_pylist()
    keypoints = table.column("keypoints").to_pylist()
    conf = table.column("conf").to_numpy()
    tracks: dict[str, MarkerTrack] = {}
    for clip in reel.clips:
        inside = np.flatnonzero((t >= clip.start_t) & (t < clip.end_t))
        before = np.flatnonzero(t < clip.start_t)
        picked = ([before[-1]] if len(before) else []) + list(inside)
        path = []
        for k in picked:
            r = rows[k]
            fp = foot_point(boxes[r], np.array(keypoints[r]), float(conf[r]), frame_height)
            if fp is not None:
                path.append((float(t[k]), fp.x, fp.y))
        if path:
            tracks[clip.id] = path
    return tracks
