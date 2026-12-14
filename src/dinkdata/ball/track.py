"""The ball stage of `dink run`: a rule-based tracker that writes ball.parquet (DESIGN 6.5).

Each frame is compared with its window's empty court and with the frame before, which gives
ball-sized blobs (`blobs`). Blobs link into smooth flights (`tracklets`), a ball never seen over
our net is dropped, and the best flight gives each frame's ball. A gap of up to 10 frames is
filled with the curves on its two sides and marked `interpolated`, but not outside the picture.

`conf` is how well the flight fits a curve, how long it is and how clear the blob is, each from
0 to 1, multiplied. A filled frame gets half the lower `conf` beside its gap. A frame with no
ball gets at most 0.5, because this tracker often misses a ball near a player. `peaks` holds the
best 3 blobs. One outside every flight scores at most 0.1.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa

from dinkdata.ball.background import background_at, read_backgrounds
from dinkdata.ball.blobs import Blobs, find_blobs
from dinkdata.ball.tracklets import (
    CURVE_POINTS,
    FULL_CONTRAST,
    Tracklet,
    choose,
    curve_at,
    follows,
    link,
    our_tracklets,
)
from dinkdata.ball.view import BallView, VideoSize, ball_view
from dinkdata.contracts.ball import BALL, MAX_PEAKS, BallRow
from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.tables import column
from dinkdata.video.reader import VideoReader

MAX_GAP_FRAMES = 10
MEET = 3.0
"""Two flights meet at a hit or a bounce when their curves come this close, in ball widths."""
LOOSE_SCORE = 0.1
NO_BALL_CONF = 0.5

Filled = tuple[float, float, float]
"""x, y and conf of a filled frame."""


def run_ball(
    video: Path,
    frames: pa.Table,
    camera: CameraCalibration | None,
    backgrounds: Path,
    out: Path,
    *,
    log: Callable[[str], None] = print,
) -> None:
    """Track the ball through `video` and write `out`, a ball.parquet. Without a camera, ball
    sizes come from the video's height and a neighbour's ball isn't dropped."""
    view, blobs = _find(video, frames, camera, backgrounds)
    times = column(frames, "t")
    tracks = link(blobs, times)
    ours = our_tracklets(tracks, view)
    table = BALL.table(_rows(blobs, ours, times, view.video_size))
    BALL.write(table, out)
    seen = column(table, "visible")
    log(
        f"ball: {len(ours)} flights, {len(tracks) - len(ours)} dropped off our court, "
        f"a ball on {seen.mean():.0%} of {len(table)} frames"
    )


def _find(
    video: Path, frames: pa.Table, camera: CameraCalibration | None, folder: Path
) -> tuple[BallView, list[Blobs]]:
    """Each frame's blobs, and the view they were found with."""
    windows = read_backgrounds(folder)
    window = windows[0]
    empty = window.image()
    view = ball_view(camera, (empty.shape[1], empty.shape[0]))
    found: list[Blobs] = []
    previous = None
    with VideoReader(video, frames) as reader:
        for frame in reader:
            if background_at(windows, frame.t) is not window:
                window = background_at(windows, frame.t)
                empty = window.image()
            before = frame.image if previous is None else previous
            found.append(find_blobs(frame.image, empty, before, view))
            previous = frame.image
    return view, found


def _rows(
    blobs: Sequence[Blobs], tracks: Sequence[Tracklet], times: np.ndarray, size: VideoSize
) -> list[BallRow]:
    chosen = choose(tracks, len(blobs))
    conf = {id(a): a.confidence() for a in tracks}
    filled = _fill(chosen, conf, times, size)
    scores = [LOOSE_SCORE * np.minimum(1.0, b.contrast / FULL_CONTRAST) for b in blobs]
    for track in tracks:
        for frame, blob, score in zip(track.frames, track.blobs, conf[id(track)], strict=True):
            scores[frame][blob] = max(scores[frame][blob], score)
    rows = []
    for k, (found, score, pick) in enumerate(zip(blobs, scores, chosen, strict=True)):
        best = np.argsort(-score, kind="stable")[:MAX_PEAKS]
        listed = zip(found.xy[best], score[best], strict=True)
        x = y = None
        sure = NO_BALL_CONF * (1 - max(score, default=0.0))
        if pick is not None:
            track, i = pick
            (x, y), sure = track.xy[i], conf[id(track)][i]
        elif k in filled:
            x, y, sure = filled[k]
        rows.append(
            BallRow(
                frame=k,
                t=float(times[k]),
                x=None if x is None else float(x),
                y=None if y is None else float(y),
                visible=x is not None,
                conf=float(sure),
                interpolated=pick is None and k in filled,
                peaks=[(float(xy[0]), float(xy[1]), float(s)) for xy, s in listed],
            )
        )
    return rows


def _fill(
    chosen: Sequence[tuple[Tracklet, int] | None],
    conf: dict[int, np.ndarray],
    times: np.ndarray,
    size: VideoSize,
) -> dict[int, Filled]:
    """A position for each frame of every short gap whose two sides are one ball. A ball whose
    curve leaves the picture, such as a lob, stays not visible there."""
    filled: dict[int, Filled] = {}
    seen = [k for k, pick in enumerate(chosen) if pick is not None]
    for left, right in zip(seen, seen[1:], strict=False):
        before, after = chosen[left], chosen[right]
        if not 1 < right - left <= MAX_GAP_FRAMES + 1 or before is None or after is None:
            continue
        gap = np.arange(left + 1, right)
        curve = _bridge(before, after, times[gap])
        if curve is not None:
            sure = min(conf[id(a)][i] for a, i in (before, after)) / 2
            inside = ((curve >= 0) & (curve <= size)).all(axis=1)
            places = zip(gap[inside], curve[inside], strict=True)
            filled.update((int(k), (x, y, sure)) for k, (x, y) in places)
    return filled


def _bridge(
    before: tuple[Tracklet, int], after: tuple[Tracklet, int], at: np.ndarray
) -> np.ndarray | None:
    """The ball's place at each time of a gap, or None when its sides can't be one ball.

    Inside one flight it is the curve through the points on both sides. Between two flights it
    follows the first one's curve until the curves are closest, then the second one's.
    """
    (a, i), (b, j) = before, after
    head = slice(max(0, i + 1 - CURVE_POINTS), i + 1)
    tail = slice(j, j + CURVE_POINTS)
    if a is b:
        near = slice(max(0, i + 1 - CURVE_POINTS // 2), j + CURVE_POINTS // 2)
        return curve_at(a.t[near], a.xy[near], at)
    if not follows(a, b):
        return None
    ends = np.array([a.t[i], *at, b.t[j]])
    first, second = curve_at(a.t[head], a.xy[head], ends), curve_at(b.t[tail], b.xy[tail], ends)
    apart = np.linalg.norm(first - second, axis=1)
    meet = int(np.argmin(apart))
    if apart[meet] > MEET * max(a.size[i], b.size[j]):
        return None
    return np.where((np.arange(len(ends)) <= meet)[:, None], first, second)[1:-1]
