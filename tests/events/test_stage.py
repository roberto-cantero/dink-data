"""The events stage on synthetic rallies: candidates.parquet and the filled events.json."""

import math

import pytest

from dinkdata.contracts.ball import BALL
from dinkdata.contracts.candidates import CANDIDATES
from dinkdata.contracts.common import load
from dinkdata.contracts.events import Bounce, Hit, Net
from dinkdata.contracts.game_log import EventLog
from dinkdata.events.stage import run_events
from dinkdata.highlights.select import select_rallies
from tests.events.rallies import SERVE_RETURN_THIRD_NET, Played, Shot, play, write_run

NEAR = 2
"""Frames a found event may be from the real one, as eval pairs them."""


@pytest.fixture(scope="module")
def played() -> Played:
    return play(SERVE_RETURN_THIRD_NET, seconds=4.0)


def stage(tmp_path, played: Played, *, players: bool = True, camera: bool = True) -> EventLog:
    folder = write_run(tmp_path / "run", played, players=players)
    size = (played.cam.image_size.width, played.cam.image_size.height)
    run_events(folder, played.frames, played.cam if camera else None, video_size=size, log=print)
    CANDIDATES.read(folder / "candidates.parquet")
    return load(EventLog, folder / "events.json")


def test_serve_return_third_shot_and_net_error(tmp_path, played):
    rally = stage(tmp_path, played).games[0].rallies[0]
    hits = [e for e in rally.events if isinstance(e, Hit)]
    bounces = [e for e in rally.events if isinstance(e, Bounce)]
    nets = [e for e in rally.events if isinstance(e, Net)]

    assert [h.player for h in hits] == [p for _, p in played.truth.hits]
    assert [h.shot_index for h in hits] == [1, 2, 3]
    for found, (frame, _) in zip(hits, played.truth.hits, strict=True):
        assert abs(found.frame - frame) <= NEAR
    assert len(bounces) == len(played.truth.bounces)
    for found, (frame, point) in zip(bounces, played.truth.bounces, strict=True):
        assert abs(found.frame - frame) <= NEAR
        assert found.court_xy is not None and math.dist(found.court_xy, point) < 1.5
        assert found.in_ is True
    assert len(nets) == 1 and played.truth.net is not None
    assert abs(nets[0].frame - played.truth.net) <= NEAR
    assert rally.end_reason == "net"
    assert rally.events[-1] is nets[0]
    assert rally.conf == played.log.games[0].rallies[0].conf


def test_the_rally_keeps_its_end_and_no_event_after_the_deciding_one(tmp_path):
    """The serve lands out and bounces again before the rallies stage's end."""
    wide = play([Shot("p1", 0.0, (14.0, 9.0), 1.1)], seconds=2.5)
    before = wide.log.games[0].rallies[0]
    first, second = (frame for frame, _ in wide.truth.bounces[:2])
    assert second < before.end_frame

    rally = stage(tmp_path, wide).games[0].rallies[0]

    assert rally.end_reason == "out"
    assert abs(rally.events[-1].frame - first) <= NEAR
    assert (rally.end_frame, rally.end_t) == (before.end_frame, before.end_t)


def test_running_the_stage_twice_writes_the_same_file(tmp_path, played):
    stage(tmp_path, played)
    once = (tmp_path / "run" / "events.json").read_bytes()

    run_events(tmp_path / "run", played.frames, played.cam, log=print)

    assert (tmp_path / "run" / "events.json").read_bytes() == once


def test_a_new_ball_track_is_decoded_as_if_the_stage_had_not_run_before(tmp_path, played):
    """The first track shows a serve that lands out, so an early end. The second shows the
    whole rally."""
    wide = play([Shot("p1", 0.0, (14.0, 9.0), 1.1)], seconds=4.0)
    first = Played(played.frames, wide.ball, played.players, played.log, played.truth, played.cam)
    folder = tmp_path / "again" / "run"
    assert stage(tmp_path / "again", first).games[0].rallies[0].end_reason == "out"

    BALL.write(played.ball, folder / "ball.parquet")
    run_events(folder, played.frames, played.cam, log=print)

    assert load(EventLog, folder / "events.json") == stage(tmp_path / "fresh", played)


def test_a_win_on_the_players_serve_keeps_serve_won_after_the_events_stage(tmp_path, played):
    won = played.log.model_copy(deep=True)
    won.games[0].rallies[0] = won.games[0].rallies[0].model_copy(update={"winner_team": "A"})
    served = Played(played.frames, played.ball, played.players, won, played.truth, played.cam)

    picks = select_rallies(stage(tmp_path, served)).picks

    assert any(p.player_id == "p1" and "serve_won" in p.reasons for p in picks)


def test_a_rally_that_ends_before_the_ball_dies_keeps_its_end(tmp_path, played):
    third, _ = played.truth.hits[2]
    cut = played.log.model_copy(deep=True)
    rally = cut.games[0].rallies[0]
    end = third + 5
    cut.games[0].rallies[0] = rally.model_copy(
        update={"end_frame": end, "end_t": float(played.frames.column("t")[end].as_py())}
    )
    short = Played(played.frames, played.ball, played.players, cut, played.truth, played.cam)

    found = stage(tmp_path, short).games[0].rallies[0]

    assert found.end_frame == end
    assert all(found.start_frame <= e.frame <= found.end_frame for e in found.events)
    assert all(found.start_t <= e.t <= found.end_t for e in found.events)
    assert not any(isinstance(e, Net) for e in found.events)


def test_without_players_every_hitter_is_null_with_lower_conf(tmp_path, played):
    named = stage(tmp_path / "named", played).games[0].rallies[0]
    blind = stage(tmp_path / "blind", played, players=False).games[0].rallies[0]

    hits = [e for e in blind.events if isinstance(e, Hit)]
    assert hits and all(h.player is None for h in hits)
    named_hits = {h.frame: h for h in named.events if isinstance(h, Hit)}
    compared = 0
    for h in hits:
        twin = next((n for f, n in named_hits.items() if abs(f - h.frame) <= NEAR), None)
        if twin is not None:
            assert h.conf < twin.conf
            compared += 1
    assert compared >= 1


def test_without_a_camera_bounces_have_no_position_and_no_in(tmp_path, played):
    log = stage(tmp_path, played, camera=False)
    bounces = [e for e in log.games[0].rallies[0].events if isinstance(e, Bounce)]

    assert log.camera is None
    assert bounces
    assert all(b.court_xy is None and b.in_ is None for b in bounces)
    assert log.games[0].rallies[0].end_reason is None


def test_a_serve_into_the_wrong_box_is_out(tmp_path):
    wide = play([Shot("p1", 0.0, (14.0, 9.0), 1.1)], seconds=2.5)
    rally = stage(tmp_path, wide).games[0].rallies[0]
    bounces = [e for e in rally.events if isinstance(e, Bounce)]

    assert bounces[0].in_ is False
    assert rally.end_reason == "out"
    assert rally.events[-1] is bounces[0]
    assert abs(bounces[0].frame - wide.truth.bounces[0][0]) <= NEAR


def test_an_unreturned_serve_bounces_twice(tmp_path):
    ace = play([Shot("p1", 0.0, (6.0, 12.0), 1.1)], seconds=2.5)
    rally = stage(tmp_path, ace).games[0].rallies[0]
    bounces = [e for e in rally.events if isinstance(e, Bounce)]

    # The second bounce is past the far baseline. It isn't a shot's first, so the lines judge it.
    assert [b.in_ for b in bounces] == [True, False]
    assert rally.end_reason == "double_bounce"
    assert rally.events[-1] is bounces[1]
    assert abs(bounces[1].frame - ace.truth.bounces[1][0]) <= NEAR


def test_a_video_size_other_than_the_calibrations_is_refused(tmp_path, played):
    folder = write_run(tmp_path / "run", played)

    with pytest.raises(ValueError, match="calibrated at 1920x1080"):
        run_events(folder, played.frames, played.cam, video_size=(1280, 720), log=print)
    assert not (folder / "candidates.parquet").exists()
