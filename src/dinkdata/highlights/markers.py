"""What a reel draws from players.parquet: the marker's path.

The marker sits on the floor under the player's feet. It starts from the foot point in pixels
(`players.foot.foot_point`) of their rows. The rows keep the box and keypoints, so the pixels come
back without another model run. A foot point from the ankles is about `ANKLE_HEIGHT_FT` above the
floor, so the marker moves down to the floor below it, with the camera's calibration. The bottom
of the box and the guess from the hips are at the floor already.

When another player covers their feet, the ankles are gone and the box ends above the feet, so the
bottom of the box would make the marker hop up and back. For a gap of up to `MAX_GAP_S`, those
points go on a straight line between the ankle points before and after it. In a longer gap, or when
those two points are more than `MAX_MOVE_FT` apart, the marker stays at the bottom of the box.

A row with no foot point adds nothing. The renderer jumps the marker to each point and holds it
there until the next one, so on any frame the marker is at the last point at or before it
(`marker_at`). Each clip's path starts at the player's last point before the clip, so the marker is
on them from the first frame. Eval's marker check reads the same path (docs/EVAL.md, "Marker
rows").
"""

import bisect
from itertools import pairwise
from typing import NamedTuple

import numpy as np
import pyarrow as pa

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.highlights import Reel
from dinkdata.court.floor import court_to_image, image_to_court, rotation
from dinkdata.highlights.render import MarkerTrack
from dinkdata.players.foot import foot_point

ANKLE_HEIGHT_FT = 0.3
"""How far the pose model's ankles are above the floor. The median over the marker's rows on 9 dev
games is 0.29 to 0.43 ft per game, with cameras 5 to 12 ft up (#297)."""

MAX_GAP_S = 1.0
"""The longest time without ankles that a line bridges. On the 3 low dev games, 1 s takes the far
players' hops from 1,492 to 954, and 3 s only to 928. On stretches where the ankles were seen, the
line's error doubles from 1 s to 2 s (#297)."""

MAX_MOVE_FT = 10.0
"""No line when the ankles before and after the gap are farther apart than this. The id has then
usually moved to another person, and the line would draw the marker between the two. On the high
and diagonal dev games, 99% of the moves over 1 s with the ankles seen are under 9 ft."""


class PathPoint(NamedTuple):
    """One marker pixel of the player, on a decoded frame."""

    frame: int
    t: float
    x: float
    y: float


def foot_path(table: pa.Table, player_id: str, *, camera: CameraCalibration) -> list[PathPoint]:
    """Every marker pixel of `player_id` in time order, from the rows `foot_point` can place.
    `camera` is the calibration of the video the rows come from."""
    ids = np.array(table.column("player_id").to_pylist(), dtype=object)
    rows = np.flatnonzero(ids == player_id)
    frames = table.column("frame").to_numpy()
    t = table.column("t").to_numpy()
    boxes = table.column("box").to_pylist()
    keypoints = table.column("keypoints").to_pylist()
    conf = table.column("conf").to_numpy()
    height = camera.image_size.height
    found = []
    for r in rows[np.argsort(frames[rows], kind="stable")]:
        fp = foot_point(boxes[r], np.array(keypoints[r]), float(conf[r]), height)
        if fp is not None:
            found.append((r, fp))
    kept = [r for r, _ in found]
    pixels = np.array([(fp.x, fp.y) for _, fp in found], dtype=float).reshape(-1, 2)
    source = np.array([fp.source for _, fp in found], dtype=object)
    ankles = source == "ankles"
    pixels[ankles] = _below_ankles(pixels[ankles], camera)
    pixels = _bridge_short_gaps(pixels, source, t[kept], camera)
    return [
        PathPoint(int(frames[r]), float(t[r]), float(x), float(y))
        for r, (x, y) in zip(kept, pixels, strict=True)
    ]


def _bridge_short_gaps(
    pixels: np.ndarray, source: np.ndarray, t: np.ndarray, camera: CameraCalibration
) -> np.ndarray:
    """`pixels` with the box points in each short gap between ankle points moved onto the line
    between them, by time. All are in time order. Ankles more than `MAX_MOVE_FT` apart, or that
    the calibration can't place, get no line."""
    size = (camera.image_size.width, camera.image_size.height)
    court = image_to_court(camera, pixels, video_size=size)
    bridged = pixels.copy()
    for a, b in pairwise(np.flatnonzero(source == "ankles")):
        box = a + 1 + np.flatnonzero(source[a + 1 : b] == "box")
        gap = t[b] - t[a]
        if not len(box) or gap > MAX_GAP_S:
            continue
        if np.linalg.norm(court[b] - court[a]) <= MAX_MOVE_FT:
            share = (t[box] - t[a]) / gap
            bridged[box] = pixels[a] + share[:, None] * (pixels[b] - pixels[a])
    return bridged


def _below_ankles(pixels: np.ndarray, camera: CameraCalibration) -> np.ndarray:
    """The pixel of the floor point straight below each ankle pixel, (N, 2) to (N, 2).

    The floor mapping gives the point where the ray through the ankle meets the floor, which is
    past the player. The ankle is on that ray, `ANKLE_HEIGHT_FT` up, so it is that share of the
    camera's height back toward the camera. A pixel the calibration can't place stays as it is.
    """
    size = (camera.image_size.width, camera.image_size.height)
    centre = -rotation(camera.rotation).T @ np.asarray(camera.translation)
    past = image_to_court(camera, pixels, video_size=size)
    below = past + (centre[:2] - past) * ANKLE_HEIGHT_FT / -centre[2]  # z points down
    moved = court_to_image(camera, below, video_size=size)
    return np.where(np.isfinite(moved).all(axis=1, keepdims=True), moved, pixels)


def marker_at(path: list[PathPoint], frame: int) -> PathPoint | None:
    """Where the marker is on `frame`: the last point at or before it, or None before the
    first. `path` is in time order, as `foot_path` gives it."""
    i = bisect.bisect_right(path, frame, key=lambda p: p.frame)
    return path[i - 1] if i else None


def marker_tracks(
    table: pa.Table, reel: Reel, *, camera: CameraCalibration
) -> dict[str, MarkerTrack]:
    """Each clip's marker path, as (t, x, y) pixels. A clip with no point of the player
    before its end gets none."""
    path = foot_path(table, reel.player_id, camera=camera)
    tracks: dict[str, MarkerTrack] = {}
    for clip in reel.clips:
        before = [p for p in path if p.t < clip.start_t]
        inside = [p for p in path if clip.start_t <= p.t < clip.end_t]
        picked = before[-1:] + inside
        if picked:
            tracks[clip.id] = [(p.t, p.x, p.y) for p in picked]
    return tracks
