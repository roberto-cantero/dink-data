"""The MP4 renderer: FFmpeg cuts, marks and joins a reel's clips (DESIGN 3.3, 6.12)."""

from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pytest

from dinkdata.contracts.highlights import Clip, Reel
from dinkdata.highlights.render import (
    MARKER_SIZE,
    TitleCard,
    marker_commands,
    render_reel,
    title_text,
)
from dinkdata.video import ffmpeg
from tests.fixtures.ffmpeg_clips import needs_ffmpeg

CARD = TitleCard(photo_crop=None, game_number=1, date=date(2026, 10, 20))


def clip(clip_id: str, rally_id: str, start_t: float, end_t: float, **extra) -> Clip:
    row = {"reasons": ["winner"], "score": 1.0}
    row.update(extra)
    return Clip(id=clip_id, rally_id=rally_id, start_t=start_t, end_t=end_t, **row)


def reel(*clips: Clip) -> Reel:
    return Reel(game_id="g1", player_id="p1", clips=list(clips), mp4=None)


def probe_duration(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    try:
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        return frames / fps
    finally:
        cap.release()


@needs_ffmpeg
def test_render_reel_writes_a_joined_mp4(synthetic_clip, tmp_path):
    out = render_reel(
        synthetic_clip,
        reel(clip("g1_p1_c1", "g1_r1", 0.2, 0.8), clip("g1_p1_c2", "g1_r2", 1.0, 1.6)),
        CARD,
        tmp_path / "reel.mp4",
    )
    assert out.exists()
    # Title card (2.5s) plus two 0.6s clips, give or take a frame either way.
    assert probe_duration(out) == pytest.approx(0.6 + 0.6 + 2.5, abs=0.2)


@needs_ffmpeg
def test_render_reel_cleans_up_its_work_dir(synthetic_clip, tmp_path):
    out = tmp_path / "reel.mp4"
    render_reel(synthetic_clip, reel(clip("g1_p1_c1", "g1_r1", 0.2, 0.8)), CARD, out)
    assert not (tmp_path / f".{out.stem}.parts").exists()


@needs_ffmpeg
def test_render_reel_with_a_photo_crop(synthetic_clip, tmp_path):
    photo = tmp_path / "photo.png"
    cv2.imwrite(str(photo), np.full((40, 30, 3), 128, dtype=np.uint8))
    card = TitleCard(photo_crop=photo, game_number=2, date=date(2026, 10, 20))
    out = render_reel(
        synthetic_clip, reel(clip("g1_p1_c1", "g1_r1", 0.2, 0.8)), card, tmp_path / "reel.mp4"
    )
    assert out.exists()


@needs_ffmpeg
def test_render_reel_with_a_marker(synthetic_clip, tmp_path):
    the_clip = clip("g1_p1_c1", "g1_r1", 0.2, 0.8)
    out = render_reel(
        synthetic_clip,
        reel(the_clip),
        CARD,
        tmp_path / "reel.mp4",
        markers={the_clip.id: [(0.2, 160.0, 90.0)]},
    )
    assert out.exists()


def test_the_title_card_shows_the_game_and_date_and_leaves_out_an_unknown_date():
    assert title_text(CARD) == "Game 1  -  2026-10-20"
    assert title_text(TitleCard(photo_crop=None, game_number=3, date=None)) == "Game 3"


def test_marker_commands_move_the_marker_in_clip_time_centred_on_the_foot():
    track = [(9.5, 100.0, 50.0), (10.0, 110.0, 60.0), (10.4, 130.0, 70.0), (12.0, 1.0, 1.0)]
    text = marker_commands(track, start_t=10.0, end_t=11.0)
    assert MARKER_SIZE == 26  # so the marker's corner is 13 px up and left of the foot
    assert text.splitlines() == [
        "0.000 [enter] overlay@marker x 97.0, [enter] overlay@marker y 47.0;",
        "0.400 [enter] overlay@marker x 117.0, [enter] overlay@marker y 57.0;",
    ]


def test_marker_commands_start_from_the_last_point_before_the_clip():
    text = marker_commands([(9.5, 100.0, 50.0), (10.5, 0.0, 0.0)], start_t=10.0, end_t=11.0)
    assert text.splitlines()[0].startswith(
        f"0.000 [enter] overlay@marker x {100 - MARKER_SIZE / 2:.1f},"
    )


@needs_ffmpeg
def test_the_marker_follows_its_track(tmp_path):
    """A black clip, so the yellow marker is the only colour in the frame."""
    import subprocess

    video = tmp_path / "black.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:size=320x240:rate=30",
         "-t", "2", "-pix_fmt", "yuv420p", str(video)],
        check=True,
    )  # fmt: skip
    the_clip = clip("g1_p1_c1", "g1_r1", 0.0, 2.0)
    track = [(0.0, 40.0, 40.0), (1.0, 250.0, 180.0)]
    out = render_reel(
        video, reel(the_clip), CARD, tmp_path / "reel.mp4", markers={the_clip.id: track}
    )
    centres = []
    for at in (2.5 + 0.5, 2.5 + 1.5):
        still = tmp_path / f"{at}.png"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", f"{at}", "-i", str(out),
             "-frames:v", "1", str(still)],
            check=True,
        )  # fmt: skip
        image = cv2.imread(str(still))
        assert image is not None
        ys, xs = np.nonzero(image.max(axis=2) > 100)
        centres.append(((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2))
    assert centres[0] == pytest.approx((40, 40), abs=3)
    assert centres[1] == pytest.approx((250, 180), abs=3)


def test_render_reel_reports_missing_tools(synthetic_clip, tmp_path, monkeypatch):
    import dinkdata.highlights.render as render_module

    monkeypatch.setattr(render_module, "missing_tools", lambda: ["ffmpeg", "ffprobe"])
    with pytest.raises(ffmpeg.FfmpegError, match="ffmpeg, ffprobe"):
        render_reel(
            synthetic_clip, reel(clip("g1_p1_c1", "g1_r1", 0.2, 0.8)), CARD, tmp_path / "reel.mp4"
        )
