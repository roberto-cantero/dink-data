"""The on-request MP4 renderer: FFmpeg cuts, marks and joins a reel's clips (DESIGN 3.3, 6.12).

Every cut re-encodes, because a cut without re-encoding can only start on a keyframe. Each clip
is cut and re-encoded on its own, the opening title card is rendered the same way from a still
image, and the pieces are then joined with another re-encode so a timestamp glitch at a join
can't carry into the output. The marker is a small circle "under the player's feet". It follows a
track of foot pixels with times, such as the player's rows in players.parquet: FFmpeg's sendcmd
filter moves the overlay to each point at its time in the clip. A track of one point keeps the
marker still.

Calls pass their arguments as a list, with no shell, and keep ffmpeg's message for errors
(`dinkdata.video.ffmpeg`, the same convention intake uses).
"""

import json
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from dinkdata.contracts.highlights import Clip, Reel
from dinkdata.video.ffmpeg import FfmpegError, missing_tools

TITLE_SECONDS = 2.5
OUTPUT_FRAME_RATE = 30
CODEC_ARGS = ("-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an")
MARKER_RADIUS = 10
MARKER_SIZE = MARKER_RADIUS * 2 + 6
MARKER_COLOR = (0, 230, 255, 255)  # BGRA, matches the court tracking marker elsewhere


MarkerTrack = Sequence[tuple[float, float, float]]
"""The marker's path: (t in video seconds, x, y in pixels) points, in time order."""


class RenderError(ValueError):
    """A reel can't be rendered: a bad clip, marker or title card."""


@dataclass(frozen=True)
class TitleCard:
    """What the reel's opening card shows (DESIGN 3.3). Never the score (ADR 0019)."""

    photo_crop: Path | None
    game_number: int
    date: date | None
    """None when the recording's date is unknown, as for some hand downloads."""


def _run(args: list[str], cwd: Path | None = None) -> None:
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise FfmpegError("ffmpeg", result.stderr)


def _probe_size(video: Path) -> tuple[int, int]:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "json", str(video),
        ],
        capture_output=True,
        text=True,
        check=False,
    )  # fmt: skip
    if result.returncode != 0:
        raise FfmpegError("ffprobe", result.stderr)
    streams = json.loads(result.stdout).get("streams") or []
    if not streams:
        raise FfmpegError("ffprobe", "the file has no video stream")
    return int(streams[0]["width"]), int(streams[0]["height"])


def title_text(card: TitleCard) -> str:
    """The title card's line of text: the game number, and the date when it is known."""
    if card.date is None:
        return f"Game {card.game_number}"
    return f"Game {card.game_number}  -  {card.date.isoformat()}"


def _draw_title_card(card: TitleCard, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    image = np.zeros((height, width, 3), dtype=np.uint8)
    if card.photo_crop is not None:
        photo = cv2.imread(str(card.photo_crop))
        if photo is None:
            raise RenderError(f"can't read photo crop {card.photo_crop}")
        crop_h = int(height * 0.6)
        crop_w = max(1, int(crop_h * photo.shape[1] / photo.shape[0]))
        photo = cv2.resize(photo, (crop_w, crop_h))
        x, y = (width - crop_w) // 2, int(height * 0.08)
        image[y : y + crop_h, x : x + crop_w] = photo
    text = title_text(card)
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    origin = ((width - text_w) // 2, height - max(text_h, int(height * 0.08)))
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def _write_marker_png(work: Path) -> Path:
    image = np.zeros((MARKER_SIZE, MARKER_SIZE, 4), dtype=np.uint8)
    center = MARKER_SIZE // 2
    cv2.circle(image, (center, center), MARKER_RADIUS, MARKER_COLOR, 3, cv2.LINE_AA)
    png = work / "marker.png"
    if not cv2.imwrite(str(png), image):
        raise RenderError(f"couldn't write {png}")
    return png


def _render_title_card(card: TitleCard, size: tuple[int, int], work: Path) -> Path:
    png = work / "title.png"
    if not cv2.imwrite(str(png), _draw_title_card(card, size)):
        raise RenderError(f"couldn't write {png}")
    out = work / "title.mp4"
    _run(
        [
            "-loop", "1", "-i", str(png),
            "-t", f"{TITLE_SECONDS:.3f}",
            "-vf", f"fps={OUTPUT_FRAME_RATE}",
            *CODEC_ARGS,
            str(out),
        ]
    )  # fmt: skip
    png.unlink()
    return out


def marker_commands(track: MarkerTrack, start_t: float, end_t: float) -> str:
    """sendcmd lines that move the marker along `track` during the clip from `start_t` to
    `end_t`, in seconds from the clip's start. The marker is centred on each point. It starts at
    the last point at or before the clip, or else the first point inside it."""
    before = [p for p in track if p[0] <= start_t]
    inside = [p for p in track if start_t < p[0] < end_t]
    points = ([before[-1]] if before else []) + inside
    lines = []
    for t, x, y in points:
        at = max(t - start_t, 0.0)
        cx, cy = x - MARKER_SIZE / 2, y - MARKER_SIZE / 2
        lines.append(
            f"{at:.3f} [enter] overlay@marker x {cx:.1f}, [enter] overlay@marker y {cy:.1f};"
        )
    return "\n".join(lines) + "\n" if lines else ""


def _render_clip(
    video: Path, clip: Clip, track: MarkerTrack | None, marker_png: Path | None, work: Path
) -> Path:
    out = (work / f"{clip.id}.mp4").resolve()
    duration = clip.end_t - clip.start_t
    args = ["-ss", f"{clip.start_t:.3f}", "-i", str(video.resolve()), "-t", f"{duration:.3f}"]
    commands = marker_commands(track, clip.start_t, clip.end_t) if track else ""
    if commands and marker_png is not None:
        script = work / f"{clip.id}.cmd"
        script.write_text(commands)
        args += ["-loop", "1", "-i", str(marker_png.resolve())]
        args += [
            "-filter_complex",
            # The script is named relative to `work`, where ffmpeg runs, so the filter graph
            # never has to escape a path.
            f"[0:v]setpts=PTS-STARTPTS,fps={OUTPUT_FRAME_RATE},sendcmd=f={script.name}[base];"
            f"[base][1:v]overlay@marker=x=-{MARKER_SIZE}:y=-{MARKER_SIZE}:shortest=1[v]",
            "-map", "[v]",
        ]  # fmt: skip
    else:
        args += ["-vf", f"setpts=PTS-STARTPTS,fps={OUTPUT_FRAME_RATE}"]
    args += [*CODEC_ARGS, str(out)]
    _run(args, cwd=work)
    return out


def _concat(parts: list[Path], out: Path) -> None:
    list_file = parts[0].parent / "concat.txt"
    list_file.write_text("".join(f"file '{p.name}'\n" for p in parts))
    _run(["-f", "concat", "-safe", "0", "-i", str(list_file), *CODEC_ARGS, str(out)])
    list_file.unlink()


def render_reel(
    video: Path,
    reel: Reel,
    card: TitleCard,
    out: Path,
    *,
    markers: Mapping[str, MarkerTrack] | None = None,
    work_dir: Path | None = None,
) -> Path:
    """Render `reel`'s clips from `video` into `out`, an MP4 that opens with the title card.

    `markers`, keyed by clip id, draws a small circle that follows that clip's track of foot
    pixels. A clip with no track, or no point near it, gets no marker.
    """
    missing = missing_tools()
    if missing:
        raise FfmpegError("ffmpeg", f"missing {', '.join(missing)} (brew install ffmpeg)")
    markers = markers or {}

    size = _probe_size(video)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = work_dir or out.parent / f".{out.stem}.parts"
    work.mkdir(parents=True, exist_ok=True)
    try:
        marker_png = _write_marker_png(work) if markers else None
        parts = [_render_title_card(card, size, work)]
        for clip in reel.clips:
            parts.append(_render_clip(video, clip, markers.get(clip.id), marker_png, work))
        _concat(parts, out)
        return out
    finally:
        for leftover in work.glob("*"):
            leftover.unlink()
        work.rmdir()
