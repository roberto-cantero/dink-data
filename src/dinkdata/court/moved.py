"""The camera-moved check: do a calibration's court lines sit on a video's paint? (DESIGN 6.3)

A calibration is wrong for a video when the camera was knocked since, or when the catalog
lists the game under another camera (#166). Both put the projected lines beside the paint.
`check_lines` compares them on the video's median picture, which has no players in it.

1. Sample points along the projected centres of the painted lines, on the camera's side of the
   net only. The far lines are seen through the net, and its white tape passes for a line.
2. At each sample, look across the line for a stripe about as wide as a 2 in line is there,
   that differs from the floor on both sides in the same way. Paint of any colour counts.
3. Fit the one shift and roll of the picture that explains the offsets, so a sideways shift
   shows even though it leaves the lines that run sideways on their paint.

The camera moved when that shift is over the limit, or when too little of the paint found lies
on the lines. It also counts as moved when almost no paint is found, because a move past the
search distance leaves none near the lines. With some paint, but less than a good calibration
finds, the check can't tell and says so. docs/COURT.md has how the limits were set and what the
check catches.

It needs only numpy. Lengths named `*_PX` are for a picture 1080 px high and scale with the
height, so nothing depends on the resolution.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.camera_clicks import CourtLine
from dinkdata.court.floor import VideoSize, court_to_image
from dinkdata.court.keypoints import COURT_LINE_ENDS
from dinkdata.court.solver import LINE_HALF_WIDTH_FT, line_centre
from dinkdata.court.zones import NET_Y

REFERENCE_HEIGHT = 1080

LIMIT_PX = 4.5
"""The largest shift that passes, and how far from its line paint may be and count as on it."""
MIN_ON_LINES = 0.6
"""The smallest share of the paint found that must be on the lines."""
MIN_FOUND_TO_PASS = 0.5
"""The smallest share of samples with paint for an "ok". A wrong camera can match a few lines."""
MIN_FOUND = 0.2
"""Below this share of samples with paint, the stripes found may all be noise. No shift is
fitted to them, and the camera counts as moved: the fewest found on a good game is 0.52."""

STEP_PX = 10.0
"""Distance between samples along a line."""
REACH_PX = 24.0
"""How far either side of a line to look for its paint."""
SPREAD_PX = (-4.0, -2.0, 0.0, 2.0, 4.0)
"""Profiles averaged along the line at each sample, which smooths noise."""
OFFSET_STEP_PX = 0.5
MIN_WIDTH_PX = 1.5
"""A line is searched for as at least this wide, since a video blurs a thinner one."""
EDGE_PX = 1.5
"""The blurred edge of the paint, left out of both the stripe and the floor beside it."""
MIN_CONTRAST = 20.0
"""How much the stripe must differ from the floor on each side, as an RGB distance of 0 to 441."""
MIN_AGREEMENT = 0.5
"""The least cosine between the two sides' colour differences. A step between two floor
colours differs in opposite ways, so it isn't a stripe."""
MIN_SAMPLES = 20
"""The fewest samples with paint that a shift is fitted to, and the fewest samples on the lines
for a verdict other than "cant_tell"."""
FIT_SCALE_PX = 2.0
"""Offsets further than this from the fitted shift count for less and less."""
FIT_STEPS = 30
DENSE = 400
"""Floor points projected per line, before picking samples evenly in pixels."""

Verdict = Literal["ok", "moved", "cant_tell"]


@dataclass(frozen=True)
class LineCheck:
    """How a calibration's lines compare with the paint in one picture."""

    verdict: Verdict
    samples: int
    """Points on the near court lines that the picture shows."""
    found: float
    """The share of samples with paint near them."""
    on_lines: float
    """The share of the paint found that lies on the lines."""
    shift_px: float | None
    """How far the picture moved at the lines, in its own pixels. None with too little paint."""

    def message(self, camera: CameraCalibration) -> str:
        """One line for the person running the pipeline."""
        name = f"{camera.camera_id} v{camera.version}"
        paint = f"paint at {self.found:.0%} of the lines, {self.on_lines:.0%} of it on them"
        shift = "" if self.shift_px is None else f", shift {self.shift_px:.1f} px"
        numbers = f"({paint}{shift})"
        if self.verdict == "ok":
            return f"camera check: {name} sits on the painted lines {numbers}"
        if self.verdict == "cant_tell":
            return (
                f"camera check: can't tell if {name} fits, too little paint is visible near its "
                f"lines {numbers}. The camera may have moved, so compare the lines with the video"
            )
        if self.shift_px is None:
            fault = (
                f"finds almost no paint near its lines {numbers}. A large move does this, and so "
                "do hidden or worn lines"
            )
        else:
            fault = f"misses the painted lines {numbers}"
        return (
            f"camera check: CAMERA MOVED? {name} {fault}. Positions in this run may be wrong. If "
            "another camera filmed the game, give the game that camera with `dink assign-camera`. "
            "If this one moved, it needs a new calibration"
        )


@dataclass(frozen=True)
class _Samples:
    """Points on the projected lines. Every array has one row per point."""

    points: np.ndarray
    normals: np.ndarray
    """Unit vectors across the line."""
    widths: np.ndarray
    """How wide the paint is there, in pixels."""

    def __len__(self) -> int:
        return len(self.points)

    def keep(self, mask: np.ndarray) -> "_Samples":
        return _Samples(self.points[mask], self.normals[mask], self.widths[mask])


def check_lines(camera: CameraCalibration, picture: np.ndarray) -> LineCheck:
    """Compare the calibration's near court lines with the paint in `picture`.

    `picture` is height x width x 3 uint8, the per-pixel median of frames across the video.
    Raises `ValueError` when its size isn't the calibration's.
    """
    height, width = picture.shape[:2]
    px = height / REFERENCE_HEIGHT
    samples = _near_lines(camera, (width, height), px)
    if not len(samples):
        return LineCheck("cant_tell", 0, 0.0, 0.0, None)
    offsets = _paint_offsets(picture, samples, px)
    hit = np.isfinite(offsets)
    found = float(hit.mean())
    on_lines = float((np.abs(offsets[hit]) <= LIMIT_PX * px).mean()) if hit.any() else 0.0
    shift = None
    if hit.sum() >= MIN_SAMPLES and found >= MIN_FOUND:
        shift = _fit_shift(samples.keep(hit), offsets[hit], px, height)
    verdict = _verdict(len(samples), found, on_lines, shift, px)
    return LineCheck(verdict, len(samples), found, on_lines, shift)


def _verdict(
    samples: int, found: float, on_lines: float, shift: float | None, px: float
) -> Verdict:
    if samples >= MIN_SAMPLES and found < MIN_FOUND:
        return "moved"
    if shift is None:
        return "cant_tell"
    if shift > LIMIT_PX * px or on_lines < MIN_ON_LINES:
        return "moved"
    return "ok" if found >= MIN_FOUND_TO_PASS else "cant_tell"


def _near_lines(camera: CameraCalibration, size: VideoSize, px: float) -> _Samples:
    """Samples along the lines on the camera's side of the net. It leaves out points outside
    the picture, near an overlay, and near another line, whose paint would be mistaken."""
    parts = [
        part
        for name in COURT_LINE_ENDS
        if (part := _along_line(camera, name, size, px)) is not None and len(part)
    ]
    if not parts:
        return _Samples(np.empty((0, 2)), np.empty((0, 2)), np.empty(0))
    line = np.concatenate([np.full(len(part), n) for n, part in enumerate(parts)])
    samples = _Samples(
        np.concatenate([p.points for p in parts]),
        np.concatenate([p.normals for p in parts]),
        np.concatenate([p.widths for p in parts]),
    )
    gaps = np.linalg.norm(samples.points[:, None] - samples.points[None], axis=2)
    gaps[line[:, None] == line[None]] = np.inf
    clear = gaps.min(axis=1) > REACH_PX * px / 2
    for mask in camera.overlay_masks:
        low, high = np.min(mask, axis=0) - REACH_PX * px, np.max(mask, axis=0) + REACH_PX * px
        clear &= ~((samples.points > low) & (samples.points < high)).all(axis=1)
    return samples.keep(clear)


def _along_line(
    camera: CameraCalibration, name: CourtLine, size: VideoSize, px: float
) -> _Samples | None:
    """Samples every `STEP_PX` along the visible near part of one painted line's centre."""
    ends = COURT_LINE_ENDS[name]
    start, end = np.array(line_centre(ends[0])), np.array(line_centre(ends[1]))
    along = (end - start) / np.linalg.norm(end - start)
    half = np.array([-along[1], along[0]]) * LINE_HALF_WIDTH_FT
    floor = start + np.linspace(0, 1, DENSE)[:, None] * (end - start)
    floor = floor[floor[:, 1] >= NET_Y]
    centre, one, other = (
        court_to_image(camera, floor + side * half, video_size=size) for side in (0, 1, -1)
    )
    seen = np.isfinite(np.hstack([centre, one, other])).all(axis=1)
    seen &= ((centre >= 0) & (centre <= size)).all(axis=1)
    if seen.sum() < 2:
        return None
    centre, one, other = centre[seen], one[seen], other[seen]
    tangents = np.gradient(centre, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
    widths = np.abs(((one - other) * normals).sum(axis=1))
    walked = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(centre, axis=0), axis=1))]
    step = STEP_PX * px
    picked = np.unique(np.searchsorted(walked, np.arange(step / 2, walked[-1], step)))
    return _Samples(centre[picked], normals[picked], widths[picked])


def _paint_offsets(picture: np.ndarray, samples: _Samples, px: float) -> np.ndarray:
    """How far the paint is from each sample along its normal, or NaN where none is found."""
    widths = np.maximum(samples.widths, MIN_WIDTH_PX * px)
    step = OFFSET_STEP_PX * px
    # The stripe's middle, the blurred edge and the floor beside it, in offset steps.
    core = np.rint(0.3 * widths / step).astype(int)
    edge = np.rint((widths / 2 + EDGE_PX * px) / step).astype(int)
    side = np.maximum(np.rint(widths / 2 / step).astype(int), 2)
    reach = round(REACH_PX / OFFSET_STEP_PX)
    ends = reach + int((edge + side).max())
    steps = np.arange(-ends, ends + 1)
    normals = samples.normals
    tangents = np.column_stack([normals[:, 1], -normals[:, 0]])
    across = samples.points[:, None] + (steps * step)[None, :, None] * normals[:, None]
    spread = np.array(SPREAD_PX)[:, None, None, None] * px * tangents[None, :, None]
    profiles = _bilinear(picture, across + spread).mean(axis=0)

    centres = np.arange(ends - reach, ends + reach + 1)
    totals = np.zeros((len(samples), len(steps) + 1, 4))
    np.cumsum(np.nan_to_num(profiles), axis=1, out=totals[:, 1:, :3])
    np.cumsum(np.isnan(profiles[..., 0]), axis=1, out=totals[:, 1:, 3])  # points off the picture
    offsets = np.full(len(samples), np.nan)
    for n, total in enumerate(totals):
        middle = _mean(total, centres - core[n], centres + core[n] + 1)
        left = middle - _mean(total, centres - edge[n] - side[n], centres - edge[n])
        right = middle - _mean(total, centres + edge[n] + 1, centres + edge[n] + side[n] + 1)
        strong = np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1)
        contrast = np.minimum(*strong)
        # A span that leaves the picture is NaN, which compares as false.
        with np.errstate(invalid="ignore"):
            stripe = (contrast >= MIN_CONTRAST) & (
                (left * right).sum(axis=1) > MIN_AGREEMENT * strong[0] * strong[1]
            )
        if stripe.any():
            best = np.argmax(np.where(stripe, contrast, 0.0))
            offsets[n] = steps[centres[best]] * step
    return offsets


def _mean(totals: np.ndarray, start: np.ndarray, stop: np.ndarray) -> np.ndarray:
    """The mean colour of each span of a profile, from its running totals. NaN for a span that
    leaves the picture."""
    spans = totals[stop] - totals[start]
    colours = spans[:, :3] / (stop - start)[:, None]
    colours[spans[:, 3] > 0] = np.nan
    return colours


def _bilinear(picture: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The picture's colours at raw video pixels, NaN outside it. Pixel (i, j)'s centre is at
    (i + 0.5, j + 0.5), as in `dinkdata.court.floor`."""
    height, width = picture.shape[:2]
    x, y = points[..., 0] - 0.5, points[..., 1] - 0.5
    inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    x, y = np.where(inside, x, 0), np.where(inside, y, 0)
    left = np.minimum(x.astype(int), width - 2)
    top = np.minimum(y.astype(int), height - 2)
    fx, fy = (x - left)[..., None], (y - top)[..., None]
    upper = picture[top, left] * (1 - fx) + picture[top, left + 1] * fx
    lower = picture[top + 1, left] * (1 - fx) + picture[top + 1, left + 1] * fx
    colours = upper * (1 - fy) + lower * fy
    colours[~inside] = np.nan
    return colours


def _fit_shift(samples: _Samples, offsets: np.ndarray, px: float, height: int) -> float:
    """The median length, at the samples, of the picture shift and roll that best explains the
    offsets. Each offset only measures movement across its line, so lines in different
    directions fix it together. Reweighted least squares ignores paint that doesn't agree."""
    arms = (samples.points - samples.points.mean(axis=0)) / (height / 2)
    normals = samples.normals
    turn = normals[:, 1] * arms[:, 0] - normals[:, 0] * arms[:, 1]
    design = np.column_stack([normals, turn])
    weights = np.ones(len(offsets))
    dx = dy = roll = 0.0
    for _ in range(FIT_STEPS):
        solution, *_ = np.linalg.lstsq(design * weights[:, None], offsets * weights, rcond=None)
        dx, dy, roll = solution
        misfit = offsets - design @ solution
        weights = 1 / (1 + (misfit / (FIT_SCALE_PX * px)) ** 2)
    moved = np.column_stack([dx - roll * arms[:, 1], dy + roll * arms[:, 0]])
    return float(np.median(np.linalg.norm(moved, axis=1)))
