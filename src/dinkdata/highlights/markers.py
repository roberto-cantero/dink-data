"""What a reel draws from players.parquet: the marker's path and the title card's photo.

The marker sits under the player's feet, at the foot point in pixels (`players.foot.foot_point`)
of their rows in each clip. The rows keep the box and keypoints, so the pixels come back without
another model run. A path starts at the player's last row before the clip, so the marker is on
them from the first frame.

The photo for the title card is the player's clearest sighting: the most confident box times its
height, among boxes that don't touch the frame's edges, so a cut-off person is never used
(DESIGN 3.3, 6.6 step 5).
"""

from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from dinkdata.contracts.common import PlayerId
from dinkdata.contracts.highlights import Reel
from dinkdata.highlights.render import MarkerTrack
from dinkdata.players.foot import foot_point


@dataclass(frozen=True)
class Sighting:
    frame: int
    box: tuple[float, float, float, float]


def _player_rows(table: pa.Table, player: PlayerId) -> np.ndarray:
    ids = np.array(table.column("player_id").to_pylist(), dtype=object)
    return np.flatnonzero(ids == player)


def marker_tracks(table: pa.Table, reel: Reel, *, frame_height: int) -> dict[str, MarkerTrack]:
    """Each clip's marker path, as (t, x, y) foot pixels. A clip with no row of the player
    before its end gets none."""
    rows = _player_rows(table, reel.player_id)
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


def best_sightings(table: pa.Table, *, frame_size: tuple[int, int]) -> dict[PlayerId, Sighting]:
    """Each named player's clearest sighting, for the photo crop."""
    width, height = frame_size
    frame = table.column("frame").to_numpy()
    boxes = table.column("box").to_pylist()
    conf = table.column("conf").to_numpy()
    best: dict[PlayerId, tuple[float, Sighting]] = {}
    for r, player in enumerate(table.column("player_id").to_pylist()):
        if player is None:
            continue
        x1, y1, x2, y2 = boxes[r]
        if x1 <= 0 or y1 <= 0 or x2 >= width or y2 >= height:
            continue
        score = float(conf[r]) * (y2 - y1)
        if player not in best or score > best[player][0]:
            best[player] = (score, Sighting(int(frame[r]), (x1, y1, x2, y2)))
    return {p: s for p, (_, s) in best.items()}
