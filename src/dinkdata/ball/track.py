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
from dinkdata.ball.flights import fill, our_flights
from dinkdata.ball.tracklets import FULL_CONTRAST, Tracklet, choose, link
from dinkdata.ball.view import BallView, VideoSize, ball_view
from dinkdata.contracts.ball import BALL, MAX_PEAKS, BallRow
from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.tables import column
from dinkdata.video.reader import VideoReader

LOOSE_SCORE = 0.1
NO_BALL_CONF = 0.5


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
    ours = our_flights(tracks, view)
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
    filled = fill(chosen, conf, times, size)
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
