"""The players, rallies and highlights stages on a synthetic clip, with fake models."""

import numpy as np
import pyarrow as pa
import pytest

from dinkdata.contracts.common import load
from dinkdata.contracts.frames import FRAMES, FrameRow
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.highlights import Highlights
from dinkdata.contracts.players import read_players, write_players
from dinkdata.highlights.stage import run_highlights
from dinkdata.players.models import Detections
from dinkdata.players.rallies import REST_LAG_S
from dinkdata.players.stage import run_players, run_rallies
from dinkdata.video.reader import VideoReader
from tests.court.cameras import calibration
from tests.fixtures.ffmpeg_clips import needs_ffmpeg

PX_PER_FT = 4.0
SERVE = [(15.0, 43.0), (5.0, 43.0), (5.0, -1.0), (15.0, 14.0)]
RALLY = [(6.0, 29.0), (14.0, 30.0), (5.0, 15.0), (15.0, 16.0)]
CAMERA = calibration((0.0, 0.0, 0.0), (0.0, 0.0, 30.0))
"""Only its id and version reach events.json; the fake floor mapping replaces it."""


def boxes_at(feet: list[tuple[float, float]]) -> np.ndarray:
    return np.array(
        [
            [x * PX_PER_FT - 4, y * PX_PER_FT - 20, x * PX_PER_FT + 4, y * PX_PER_FT]
            for x, y in feet
        ],
        dtype=np.float32,
    )


class Detector:
    """Four people in a serve formation for the first 1.4 s of sampled frames, then a rally."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, image, region=None) -> Detections:
        self.calls += 1
        feet = SERVE if self.calls <= 15 else RALLY
        return Detections(boxes_at(feet), np.full(4, 0.9, dtype=np.float32))


def pose(image, boxes):
    k = np.zeros((len(boxes), 17, 3), dtype=np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        k[i, :, :] = ((x1 + x2) / 2, (y1 + y2) / 2, 0.9)
        k[i, 15], k[i, 16] = (x1, y2, 0.9), (x2, y2, 0.9)
    return k


def quiet(_: str) -> None:
    pass


def to_court(pixels):
    return np.asarray(pixels, dtype=float) / PX_PER_FT


@pytest.fixture
def frames(synthetic_clip):
    with VideoReader(synthetic_clip) as reader:
        rows = [FrameRow(frame=i, t=float(t), dropped_before=0, duplicate=False)
                for i, t in enumerate(reader.times)]  # fmt: skip
    return FRAMES.table(rows)


def test_players_then_rallies_write_valid_files_with_one_serve(synthetic_clip, frames, tmp_path):
    out = tmp_path / "run"
    run_players(
        synthetic_clip, frames, CAMERA, out, detect=Detector(), pose=pose, to_court=to_court,
        log=lambda _: None,
    )  # fmt: skip
    table = read_players(out / "players.parquet")
    assert set(table.column("player_id").to_pylist()) == {"p1", "p2", "p3", "p4"}
    assert (out / "crops" / "p1.jpg").exists()

    log = run_rallies("v_0123456789abcdef", frames, CAMERA, 30.0, out, log=lambda _: None)
    assert load(EventLog, out / "events.json") == log
    (game,) = log.games
    (rally,) = game.rallies
    assert rally.serve.server == "p1"
    assert rally.serve.side == "right"
    assert rally.winner_team is None
    assert log.camera is not None and log.camera.id == CAMERA.camera_id
    assert [p.crop for p in log.players][0] == "crops/p1.jpg"
    assert log.segments[0].type == "game"


def test_running_the_rallies_stage_again_replaces_the_copy(synthetic_clip, frames, tmp_path):
    out = tmp_path / "run"
    run_players(synthetic_clip, frames, CAMERA, out, detect=Detector(), pose=pose,
                to_court=to_court, log=quiet)  # fmt: skip
    copy = out / "rallies_stage.json"
    first = run_rallies("v_0123456789abcdef", frames, CAMERA, 30.0, out, log=quiet)
    assert load(EventLog, copy) == first

    second = run_rallies("v_0123456789abcdee", frames, CAMERA, 30.0, out, log=quiet)

    assert load(EventLog, copy) == second != first
    assert copy.read_bytes() == (out / "events.json").read_bytes()


def test_rallies_read_the_formations_colours_from_the_video(synthetic_clip, frames, tmp_path):
    out = tmp_path / "run"
    run_players(synthetic_clip, frames, CAMERA, out, detect=Detector(), pose=pose,
                to_court=to_court, log=quiet)  # fmt: skip
    lines: list[str] = []
    log = run_rallies(
        "v_0123456789abcdef", frames, CAMERA, 30.0, out, video=synthetic_clip, log=lines.append
    )
    (rally,) = log.games[0].rallies
    # One serve has nothing to compare its colours with, so the tracks name the server.
    assert rally.serve.server == "p1"
    assert rally.serve.conf >= 0.5
    assert not any("no video" in line for line in lines)


def test_rallies_read_colours_when_only_the_servers_partner_is_seen(
    synthetic_clip, frames, tmp_path
):
    """The camera cuts off the server for the whole formation. The serve is still found, with an
    unknown server, and the highlights stage still runs."""
    out = tmp_path / "run"
    run_players(synthetic_clip, frames, CAMERA, out, detect=Detector(), pose=pose,
                to_court=to_court, log=quiet)  # fmt: skip
    table = read_players(out / "players.parquet")
    ids, t = table["player_id"].to_pylist(), table["t"].to_pylist()
    cut = table.filter(pa.array([p != "p1" or at > 1.5 for p, at in zip(ids, t, strict=True)]))
    write_players(cut, out / "players.parquet")
    log = run_rallies(
        "v_0123456789abcdef", frames, CAMERA, 30.0, out, video=synthetic_clip, log=quiet
    )
    (rally,) = log.games[0].rallies
    assert rally.serve.server == "p1"
    assert rally.serve.conf < 0.5
    assert rally.conf >= 0.5
    highlights = run_highlights(
        out, CAMERA, bucket_prefix="x", video=None, card_date=None, log=quiet
    )
    assert sorted(r.player_id for r in highlights.reels) == ["p1", "p2", "p3", "p4"]


@needs_ffmpeg
def test_highlights_cut_and_render_a_reel_per_player(synthetic_clip, frames, tmp_path):
    out = tmp_path / "run"
    run_players(synthetic_clip, frames, CAMERA, out, detect=Detector(), pose=pose,
                to_court=to_court, log=quiet)  # fmt: skip
    run_rallies("v_0123456789abcdef", frames, CAMERA, 30.0, out, log=quiet)
    highlights = run_highlights(
        out, CAMERA, bucket_prefix="runs/r1/v_0123456789abcdef", video=synthetic_clip,
        card_date=None, log=quiet,
    )  # fmt: skip
    assert load(Highlights, out / "highlights.json") == highlights
    assert sorted(r.player_id for r in highlights.reels) == ["p1", "p2", "p3", "p4"]
    for reel in highlights.reels:
        assert reel.mp4 is not None
        assert reel.mp4.path == f"runs/r1/v_0123456789abcdef/reels/g1_{reel.player_id}.mp4"
        assert (out / "reels" / f"g1_{reel.player_id}.mp4").exists()


def test_highlights_without_a_video_write_clips_only(synthetic_clip, frames, tmp_path):
    out = tmp_path / "run"
    run_players(synthetic_clip, frames, CAMERA, out, detect=Detector(), pose=pose,
                to_court=to_court, log=quiet)  # fmt: skip
    run_rallies("v_0123456789abcdef", frames, CAMERA, 30.0, out, log=quiet)
    highlights = run_highlights(
        out, CAMERA, bucket_prefix="x", video=None, card_date=None, log=quiet
    )
    assert all(r.mp4 is None for r in highlights.reels)
    assert not (out / "reels").exists()


def test_rallies_end_at_the_ball_unless_told_to_use_the_serve_rule(
    synthetic_clip, frames, tmp_path
):
    from dinkdata.contracts.ball import BALL, BallRow

    out = tmp_path / "run"
    run_players(synthetic_clip, frames, CAMERA, out, detect=Detector(), pose=pose,
                to_court=to_court, log=quiet)  # fmt: skip
    times = frames.column("t").to_pylist()
    rows = [BallRow(frame=i, t=t, x=1.0, y=1.0, visible=True, conf=0.9, interpolated=False,
                    peaks=[]) for i, t in enumerate(times) if 0.05 < t < 0.4]  # fmt: skip
    BALL.write(BALL.table(rows), out / "ball.parquet")
    by_ball = run_rallies("v_0123456789abcdef", frames, CAMERA, 30.0, out, log=quiet)
    by_serve = run_rallies(
        "v_0123456789abcdef", frames, CAMERA, 30.0, out, use_ball=False, log=quiet
    )
    assert by_ball.games[0].rallies[0].end_t == pytest.approx(max(t for t in times if t < 0.4))
    assert by_serve.games[0].rallies[0].end_t == pytest.approx(times[-1])


def test_serves_are_marked_by_the_ball_and_the_log_counts_the_dropped(
    synthetic_clip, frames, tmp_path, monkeypatch
):
    """The clip holds one serve and is too short to judge it, so the rule is stood in for by one
    that adds a serve with no ball."""
    from dataclasses import replace

    from dinkdata.contracts.ball import BALL, BallRow
    from dinkdata.players import stage

    out = tmp_path / "run"
    run_players(synthetic_clip, frames, CAMERA, out, detect=Detector(), pose=pose,
                to_court=to_court, log=quiet)  # fmt: skip
    rows = [BallRow(frame=i, t=t, x=1.0, y=1.0, visible=True, conf=0.9, interpolated=False,
                    peaks=[]) for i, t in enumerate(frames.column("t").to_pylist())]  # fmt: skip
    BALL.write(BALL.table(rows), out / "ball.parquet")
    seen = []

    def mark(calls, ball):
        seen.append(len(ball.t))
        # A minute later and from the other side, or game mode would call the run a drill
        first, late = calls[0], calls[0].t + 60
        side = "left" if first.side == "right" else "right"
        false = replace(first, t=late, formation_start_t=late, side=side, no_ball=True)
        return [first, replace(false, frame=first.frame + 1000)]

    monkeypatch.setattr(stage, "mark_no_ball", mark)
    lines: list[str] = []
    log = run_rallies("v_0123456789abcdef", frames, CAMERA, 30.0, out, log=lines.append)
    assert seen == [len(rows)]
    assert [len(g.rallies) for g in log.games] == [1]
    assert any("1 of them dropped with no ball after them" in line for line in lines)


def test_serves_from_the_ball_join_the_game_and_the_log_counts_them(
    synthetic_clip, frames, tmp_path, monkeypatch
):
    """The clip holds one serve and is too short for another, so both rules are stood in for."""
    from dataclasses import replace

    from dinkdata.contracts.ball import BALL, BallRow
    from dinkdata.players import stage
    from dinkdata.players.flights import Flight
    from dinkdata.players.rallies import serve_calls

    out = tmp_path / "run"
    run_players(synthetic_clip, frames, CAMERA, out, detect=Detector(), pose=pose,
                to_court=to_court, log=quiet)  # fmt: skip
    rows = [BallRow(frame=i, t=t, x=1.0, y=1.0, visible=True, conf=0.9, interpolated=False,
                    peaks=[]) for i, t in enumerate(frames.column("t").to_pylist())]  # fmt: skip
    BALL.write(BALL.table(rows), out / "ball.parquet")
    flight = Flight(start_t=1.6, cross_t=1.7, half="near", x=15.0)
    given = []

    def add(calls, flights, ball, table):
        given.append((flights, len(ball.t), table.num_rows))
        first = calls[0]
        t, frame = float(ball.clock_t[48]), int(ball.clock_frame[48])
        return [first, replace(first, t=t, frame=frame, formation_start_t=t - 0.1)]

    timed_with = []

    def calls(table, ball, flights):
        timed_with.append(flights)
        return serve_calls(table, ball, flights)

    monkeypatch.setattr(stage, "find_flights", lambda ball, camera: [flight])
    monkeypatch.setattr(stage, "serve_calls", calls)
    monkeypatch.setattr(stage, "add_ball_serves", add)
    lines: list[str] = []
    log = run_rallies("v_0123456789abcdef", frames, CAMERA, 30.0, out, log=lines.append)
    assert [len(g.rallies) for g in log.games] == [2]
    assert [(f, n) for f, n, _ in given] == [([flight], len(rows))]
    assert timed_with == [[flight]]
    assert any("1 more from the ball" in line for line in lines)


def test_rallies_come_from_play_only_when_the_model_is_given(
    synthetic_clip, frames, tmp_path, monkeypatch
):
    """The clip holds one serve, so the model and what it makes of the serves are stood in for."""
    from types import SimpleNamespace

    from dinkdata.contracts.ball import BALL, BallRow
    from dinkdata.players import stage

    out = tmp_path / "run"
    run_players(synthetic_clip, frames, CAMERA, out, detect=Detector(), pose=pose,
                to_court=to_court, log=quiet)  # fmt: skip
    rows = [BallRow(frame=i, t=t, x=1.0, y=1.0, visible=True, conf=0.9, interpolated=False,
                    peaks=[]) for i, t in enumerate(frames.column("t").to_pylist())]  # fmt: skip
    BALL.write(BALL.table(rows), out / "ball.parquet")
    given = []

    def serves(calls, spans, flights, ball, people, hits):
        given.append((spans, hits))
        return list(calls)

    monkeypatch.setattr(stage, "play_serves", serves)
    model = SimpleNamespace(config=SimpleNamespace(windows=(1.0,)), play=lambda inputs: [(0, 1)])
    video = "v_0123456789abcdef"
    run_rallies(video, frames, CAMERA, 30.0, out, log=quiet)
    assert given == []
    run_rallies(video, frames, CAMERA, 30.0, out, play=model, log=quiet)  # type: ignore[arg-type]
    assert given == [([(0, 1)], None)]


def test_the_rallies_stage_measures_rest_in_picture_heights(
    synthetic_clip, frames, tmp_path, monkeypatch
):
    from dinkdata.contracts.ball import BALL, BallRow
    from dinkdata.players import stage

    out = tmp_path / "run"
    run_players(synthetic_clip, frames, CAMERA, out, detect=Detector(), pose=pose,
                to_court=to_court, log=quiet)  # fmt: skip
    rows = [BallRow(frame=i, t=t, x=1.0, y=1.0, visible=True, conf=0.9, interpolated=False,
                    peaks=[]) for i, t in enumerate(frames.column("t").to_pylist())]  # fmt: skip
    BALL.write(BALL.table(rows), out / "ball.parquet")
    heights = []

    def rest(ball, height):
        heights.append(height)
        return np.array([0.8])

    monkeypatch.setattr(stage, "ball_at_rest", rest)
    video = "v_0123456789abcdef"
    by_ball = run_rallies(video, frames, CAMERA, 30.0, out, log=quiet)
    by_serve = run_rallies(video, frames, CAMERA, 30.0, out, use_ball=False, log=quiet)
    assert set(heights) == {CAMERA.image_size.height}
    assert by_ball.games[0].rallies[0].end_t == pytest.approx(0.8 + REST_LAG_S, abs=0.04)
    assert by_serve.games[0].rallies[0].end_t > 1.9
