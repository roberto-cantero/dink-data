"""The players stage's work on each sampled frame (DESIGN 6.6 steps 1 to 4). Owner: Marti.

This is the M0 spike's extract loop (#47), moved into the package. In each sampled frame the
detector finds people, and only those whose box bottom lands near our court get keypoints. A
person's foot point (`foot.foot_point`) goes through the floor mapping, and people whose feet are
on our court with margins (`serve_check.on_court`) are tracked with ByteTrack and get a colour
feature. The models and the floor mapping come in as arguments, so tests run with fakes.

Frames are sampled every `STEP_S` seconds of frame time, never by counting frames (ADR 0005).
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pyarrow as pa

from dinkdata.contracts.common import PlayerId, team_of
from dinkdata.contracts.players import KEYPOINTS, PLAYERS_SCHEMA
from dinkdata.court import zones
from dinkdata.players.appearance import colour_feature
from dinkdata.players.bytetrack import ByteTrack
from dinkdata.players.foot import foot_point
from dinkdata.players.models import Detections
from dinkdata.players.naming import Tracked
from dinkdata.players.serve_check import on_court
from dinkdata.video.reader import VideoFrame

STEP_S = 0.1
"""Seconds of frame time between sampled frames, as in the spike."""
MAX_LOST = 30
"""Sampled frames a lost track is kept: 3 seconds at `STEP_S` when no frames are dropped,
longer across a gap of dropped frames."""
SINGLE_TRACKS = 2**30
"""Track ids from here on are single sightings that ByteTrack left out of every track, so each
row still has its own track id (players.parquet allows one row per frame and track)."""
COARSE_MARGIN_FT = 15.0
"""Feet around the court within which a box bottom gets keypoints, before the real filter."""

ToCourt = Callable[[np.ndarray], np.ndarray]
"""Pixels (n x 2) to court feet (n x 2), NaN where the mapping has no answer."""


class Detect(Protocol):
    def __call__(self, image: np.ndarray, region: Sequence[float] | None = None) -> Detections: ...


class Pose(Protocol):
    def __call__(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class Extracted:
    """Everyone on our court in every sampled frame, one row each, sorted by frame then track."""

    tracked: Tracked
    box: np.ndarray
    keypoints: np.ndarray
    conf: np.ndarray
    foot_conf: np.ndarray
    estimated: np.ndarray


def sample_frames(
    times: np.ndarray, start_t: float, end_t: float, *, step: float = STEP_S
) -> list[int]:
    """Frame indices from `start_t` up to `end_t`, at least `step` seconds apart by their
    timestamps."""
    picked: list[int] = []
    for i in range(int(np.searchsorted(times, start_t)), int(np.searchsorted(times, end_t))):
        if not picked or times[i] - times[picked[-1]] >= step - 1e-6:
            picked.append(i)
    return picked


def _near_court(feet: np.ndarray) -> np.ndarray:
    m = COARSE_MARGIN_FT
    x, y = feet[:, 0], feet[:, 1]
    with np.errstate(invalid="ignore"):
        return (x >= -m) & (x <= zones.WIDTH + m) & (y >= -m) & (y <= zones.LENGTH + m)


def extract(
    frames: Iterable[VideoFrame],
    detect: Detect,
    pose: Pose,
    to_court: ToCourt,
    *,
    log: Callable[[str], None] | None = None,
    log_every: int = 600,
) -> Extracted:
    """Find, place and track everyone on our court in time-ordered sampled frames."""
    tracker = ByteTrack(max_lost=MAX_LOST)
    single = SINGLE_TRACKS
    cols: dict[str, list[Any]] = {
        k: []
        for k in ("frame", "t", "feet", "colour", "track", "box", "kps", "conf", "fconf", "est")
    }
    for n, frame in enumerate(frames, start=1):
        image = frame.image
        found = detect(image)
        boxes, conf = found.boxes, found.conf
        if len(boxes):
            bottoms = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
            near = _near_court(to_court(bottoms))
            boxes, conf = boxes[near], conf[near]
        kps = pose(image, boxes)
        keep: list[int] = []
        feet: list[tuple[float, float, float, bool]] = []
        for i in range(len(boxes)):
            fp = foot_point(boxes[i], kps[i], float(conf[i]), image.shape[0])
            if fp is None:
                continue
            x, y = to_court(np.array([[fp.x, fp.y]], dtype=np.float64))[0]
            if np.isfinite(x) and np.isfinite(y) and on_court(x, y):
                keep.append(i)
                feet.append((float(x), float(y), fp.conf, fp.estimated))
        kept = np.array(keep, dtype=int)
        ids = tracker.update(boxes[kept], conf[kept])
        for j in np.flatnonzero(ids < 0):
            ids[j] = single
            single += 1
        for j in np.argsort(ids, kind="stable"):
            i = keep[j]
            x, y, foot_conf, estimated = feet[j]
            cols["frame"].append(np.int64(frame.index))
            cols["t"].append(np.float64(frame.t))
            cols["feet"].append(np.array([x, y]))
            cols["colour"].append(colour_feature(image, boxes[i], kps[i]))
            cols["track"].append(np.int64(ids[j]))
            cols["box"].append(boxes[i].astype(np.float32))
            cols["kps"].append(kps[i].astype(np.float32))
            cols["conf"].append(np.float32(conf[i]))
            cols["fconf"].append(np.float32(foot_conf))
            cols["est"].append(np.bool_(estimated))
        if log is not None and n % log_every == 0:
            log(f"players: t {frame.t:.0f} s")

    def stack(key: str, shape: tuple[int, ...], dtype: type) -> np.ndarray:
        return np.stack(cols[key]) if cols[key] else np.zeros((0, *shape), dtype=dtype)

    return Extracted(
        tracked=Tracked(
            frame=stack("frame", (), np.int64),
            t=stack("t", (), np.float64),
            feet=stack("feet", (2,), np.float64),
            colour=stack("colour", (0,), np.float32),
            track=stack("track", (), np.int64),
        ),
        box=stack("box", (4,), np.float32),
        keypoints=stack("kps", (KEYPOINTS, 3), np.float32),
        conf=stack("conf", (), np.float32),
        foot_conf=stack("fconf", (), np.float32),
        estimated=stack("est", (), np.bool_),
    )


def _fixed(values: np.ndarray, *sizes: int) -> pa.Array:
    array: pa.Array = pa.array(values.astype(np.float32).ravel(), type=pa.float32())
    for size in reversed(sizes):
        array = pa.FixedSizeListArray.from_arrays(array, size)
    return array


def players_table(found: Extracted, ids: Sequence[PlayerId | None]) -> pa.Table:
    """players.parquet from the extracted rows and each row's player id."""
    n = len(found.tracked.frame)
    if len(ids) != n:
        raise ValueError(f"{len(ids)} ids for {n} rows")
    columns = {
        "frame": pa.array(found.tracked.frame, type=pa.int64()),
        "t": pa.array(found.tracked.t, type=pa.float64()),
        "player_id": pa.array(list(ids), type=pa.string()),
        "track_id": pa.array(found.tracked.track, type=pa.int32()),
        "team": pa.array([None if p is None else team_of(p) for p in ids], type=pa.string()),
        "box": _fixed(found.box, 4),
        "keypoints": _fixed(found.keypoints, KEYPOINTS, 3),
        "foot_court": _fixed(found.tracked.feet, 2),
        "estimated_foot": pa.array(found.estimated, type=pa.bool_()),
        "conf": pa.array(found.conf, type=pa.float32()),
        "foot_conf": pa.array(found.foot_conf, type=pa.float32()),
    }
    arrays = [columns[f.name].cast(f.type) for f in PLAYERS_SCHEMA]
    return pa.Table.from_arrays(arrays, schema=PLAYERS_SCHEMA)
