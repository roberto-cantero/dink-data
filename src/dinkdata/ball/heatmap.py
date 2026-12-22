"""The ball stage with the trained tracker (DESIGN 6.5): a video in, ball.parquet out.

The network reads the video in windows of consecutive frames, with the window's empty court, and
gives each frame a heat map. A frame's ball is the map's strongest peak, when that scores at
least `VISIBLE`. `peaks` holds the best 3. `conf` is the peak's score, or 1 minus the best score
on a frame with no ball. Nothing is `interpolated`, because peaks aren't linked over time yet
(#220).

A model lives in `models/ball/{version}/` of the local bucket folder. `dink run` never downloads
it.
"""

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

import numpy as np
import pyarrow as pa

from dinkdata.ball.background import background_at, read_backgrounds
from dinkdata.ball.crop import CourtCrop, court_crop
from dinkdata.ball.view import ball_view
from dinkdata.contracts.ball import BALL, MAX_PEAKS, BallRow
from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.tables import column
from dinkdata.video.reader import VideoReader

if TYPE_CHECKING:
    import torch

MODELS = "models/ball"
"""Where the bucket keeps the trained trackers, one folder for each version."""
MODEL_FILE = "model.pt"
VERSION = r"v[1-9][0-9]*"
"""The name of a trained tracker's version, such as v1."""
VISIBLE = 0.1
"""The lowest score of a frame's best peak that counts as the ball. The loss leaves scores low,
because it hardly corrects a pixel that is nearly right. 0.1 had the highest F1 of 0.05 to 0.5 on
6 train videos (360 frames) kept out of a training run: 0.83, against 0.62 at 0.5. Dev wasn't
used."""
LEAST_PEAK = 0.01
"""A weaker peak isn't listed in `peaks`."""
APART = 4
"""Two peaks of one frame are more than this many crop pixels apart, across or down. Like
`AROUND`, it goes with the size of the spots a network is trained on, which is in crop pixels."""
CANDIDATES = 12
"""Peaks looked at before those that are one ball are joined."""
AROUND = 2
"""A peak's place is the mean of the pixels up to this far from it, weighted by their scores."""

T = TypeVar("T")
Peaks = tuple[np.ndarray, np.ndarray]
"""Frames x MAX_PEAKS x 2 places in crop pixels, and frames x MAX_PEAKS scores, best first."""


def run_trained_ball(
    video: Path,
    frames: pa.Table,
    camera: CameraCalibration | None,
    backgrounds: Path,
    out: Path,
    model: Path,
    *,
    device: str,
    log: Callable[[str], None] = print,
) -> None:
    """Track the ball through `video` with the network in `model` and write `out`."""
    import torch

    from dinkdata.ball.network import load_network, stack

    network, config = load_network(model, device)
    windows = read_backgrounds(backgrounds)
    empty = windows[0].image()
    crop = court_crop(
        ball_view(camera, (empty.shape[1], empty.shape[0])), config.width, config.height
    )
    empties = {w.path: crop.picture(w.image()) for w in windows}
    mask = torch.from_numpy(crop.mask).to(device)
    rows: list[BallRow] = []
    with VideoReader(video, frames) as reader, torch.inference_mode():
        for t, new, pictures in _ahead(_windows(reader, crop, config.frames)):
            background = empties[background_at(windows, float(np.median(t))).path]
            inputs = stack(*(torch.from_numpy(a)[None].to(device) for a in (pictures, background)))
            with autocast(device):
                logits = network(inputs)[0]
            xy, scores = find_peaks(logits.float().sigmoid() * mask)
            xy = crop.to_video(xy)
            rows += [_row(len(rows) + i, t[i], xy[i - new], scores[i - new]) for i in range(new)]
    table = BALL.table(rows)
    BALL.write(table, out)
    seen = column(table, "visible")
    log(f"ball: a ball on {seen.mean():.0%} of {len(table)} frames, with the trained tracker")


def autocast(device: str) -> "torch.autocast":
    """bfloat16 on a CUDA GPU, which needs no loss scaling, and full precision elsewhere."""
    import torch

    return torch.autocast(
        "cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16, enabled=device == "cuda"
    )


def _windows(
    reader: Iterable, crop: CourtCrop, size: int
) -> Iterator[tuple[np.ndarray, int, np.ndarray]]:
    """The times of the new frames, how many there are, and the window's pictures. The new
    frames come last. The last window starts with frames that were already read, and a video
    shorter than a window repeats its first frame."""
    before: list[np.ndarray] = []
    pictures: list[np.ndarray] = []
    times: list[float] = []

    def window() -> tuple[np.ndarray, int, np.ndarray]:
        full = [*before, *pictures][-size:]
        full = [full[0]] * (size - len(full)) + full
        return np.array(times), len(times), np.stack(full)

    for frame in reader:
        pictures.append(crop.picture(frame.image))
        times.append(frame.t)
        if len(pictures) == size:
            yield window()
            before, pictures, times = pictures, [], []
    if pictures:
        yield window()


def _ahead(items: Iterator[T]) -> Iterator[T]:
    """`items`, with the next one read in a thread while the GPU works on this one."""
    end = object()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(next, items, end)
        while (item := future.result()) is not end:
            future = pool.submit(next, items, end)
            yield item  # type: ignore[misc]


def find_peaks(heat: "torch.Tensor") -> Peaks:
    """The best peaks of each heat map. `heat` is frames x height x width, 0 to 1. A frame with
    fewer peaks has scores of 0 in their place."""
    import torch
    import torch.nn.functional as F

    count, _, width = heat.shape
    highest = F.max_pool2d(heat[None], 2 * APART + 1, stride=1, padding=APART)[0]
    tops = torch.where(heat == highest, heat, 0).flatten(1)
    scores, places = tops.topk(CANDIDATES, dim=1)
    row, col = places // width, places % width
    near = torch.arange(-AROUND, AROUND + 1, device=heat.device)
    down, across = torch.meshgrid(near, near, indexing="ij")
    padded = F.pad(heat, (AROUND,) * 4)
    patch = padded[
        torch.arange(count, device=heat.device)[:, None, None, None],
        row[..., None, None] + down + AROUND,
        col[..., None, None] + across + AROUND,
    ]
    total = patch.sum((-1, -2)).clamp_min(1e-9)
    x = col + 0.5 + (patch * across).sum((-1, -2)) / total
    y = row + 0.5 + (patch * down).sum((-1, -2)) / total
    xy = torch.stack([x, y], dim=-1).cpu().double().numpy()
    return _separate(xy, torch.stack([col, row], dim=-1).cpu().numpy(), scores.cpu().double())


def _separate(xy: np.ndarray, pixels: np.ndarray, scores: "torch.Tensor") -> Peaks:
    """The best `MAX_PEAKS` of each frame, without a second peak for one ball: neighbouring
    pixels can tie for the highest score."""
    best_xy = np.zeros((len(xy), MAX_PEAKS, 2))
    best = np.zeros((len(xy), MAX_PEAKS))
    for frame, score in enumerate(scores.numpy()):
        kept: list[int] = []
        for i in np.flatnonzero(score):
            apart = np.abs(pixels[frame, kept] - pixels[frame, i]).max(axis=-1)
            if len(kept) < MAX_PEAKS and (apart > APART).all():
                kept.append(int(i))
        best_xy[frame, : len(kept)] = xy[frame, kept]
        best[frame, : len(kept)] = score[kept]
    return best_xy, best


def _row(frame: int, t: float, xy: np.ndarray, scores: np.ndarray) -> BallRow:
    best = float(scores[0])
    visible = best >= VISIBLE
    x, y = (float(v) for v in xy[0])
    return BallRow(
        frame=frame,
        t=float(t),
        x=x if visible else None,
        y=y if visible else None,
        visible=visible,
        conf=best if visible else 1 - best,
        interpolated=False,
        peaks=[
            (float(p[0]), float(p[1]), float(s))
            for p, s in zip(xy, scores, strict=True)
            if s >= LEAST_PEAK
        ],
    )
