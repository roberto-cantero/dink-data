"""The events stage on synthetic rallies: candidates.parquet and the filled events.json.

A small trained spotter finds the candidates. It learned from other made-up rallies.
"""

import math

import numpy as np
import pytest

from dinkdata.contracts.ball import BALL
from dinkdata.contracts.candidates import CANDIDATES
from dinkdata.contracts.common import dump, load
from dinkdata.contracts.events import Bounce, Hit, Net
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.tables import column
from dinkdata.events.candidate import Candidate
from dinkdata.events.flight import WallRule
from dinkdata.events.stage import run_events
from dinkdata.events.train import SpotterConfig, train
from dinkdata.events.trained import TrainedSpotter, load_spotter
from dinkdata.events.wrists import PLAYER_IDS, Wrists
from dinkdata.highlights.select import select_rallies
from tests.events.rallies import SERVE_RETURN_THIRD_NET, Played, Shot, play, write_run
from tests.events.silver import RUN_ID, silver_bucket, silver_log, video_id

NEAR = 2
"""Frames a found event may be from the real one, as eval pairs them."""


def quiet(line: str) -> None:
    """Drop a log line."""


def lone_serve(seed: int) -> Played:
    """A serve nobody returns, in or out."""
    rng = np.random.default_rng([seed, 9])
    target = (float(rng.uniform(2, 17)), float(rng.uniform(7, 14)))
    serve = Shot("p1", 0.0, target, float(rng.uniform(1.0, 1.2)))
    return play([serve], seconds=2.5, hidden_around_hits=int(rng.integers(2, 5)))


@pytest.fixture(scope="module")
def spotter(tmp_path_factory) -> TrainedSpotter:
    """Trained on 24 rallies with returns and 12 lone serves."""
    bucket = silver_bucket(tmp_path_factory.mktemp("bucket"), 24)
    for n in range(12):
        serve, video = lone_serve(n), video_id(100 + n)
        bucket.game(video, serve)
        bucket.silver(silver_log(serve, video))
    return load_spotter(train(bucket.folder, "v1", SpotterConfig(run=RUN_ID), log=quiet))


@pytest.fixture(scope="module")
def played() -> Played:
    return play(SERVE_RETURN_THIRD_NET, seconds=4.0)


def stage(
    tmp_path, played: Played, spotter: TrainedSpotter, *, players: bool = True, camera: bool = True
) -> EventLog:
    folder = write_run(tmp_path / "run", played, players=players)
    size = (played.cam.image_size.width, played.cam.image_size.height)
    cam = played.cam if camera else None
    run_events(folder, played.frames, cam, spotter=spotter, video_size=size, log=print)
    CANDIDATES.read(folder / "candidates.parquet")
    return load(EventLog, folder / "events.json")


def test_serve_return_third_shot_and_net_error(tmp_path, played, spotter):
    rally = stage(tmp_path, played, spotter).games[0].rallies[0]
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


def test_the_rally_keeps_its_end_and_no_event_after_the_deciding_one(tmp_path, spotter):
    """The serve lands out and bounces again before the rallies stage's end."""
    wide = play([Shot("p1", 0.0, (14.0, 9.0), 1.1)], seconds=2.5)
    before = wide.log.games[0].rallies[0]
    first, second = (frame for frame, _ in wide.truth.bounces[:2])
    assert second < before.end_frame

    rally = stage(tmp_path, wide, spotter).games[0].rallies[0]

    assert rally.end_reason == "out"
    assert abs(rally.events[-1].frame - first) <= NEAR
    assert (rally.end_frame, rally.end_t) == (before.end_frame, before.end_t)


def late(served: Played, frames: int) -> Played:
    """The same rally, in a run that starts it and its game `frames` after the real serve."""
    start = served.truth.hits[0][0] + frames
    t = float(served.frames.column("t")[start].as_py())
    log = served.log.model_copy(deep=True)
    for part in (log.games[0], log.games[0].rallies[0]):
        part.start_frame, part.start_t = start, t
    return Played(served.frames, served.ball, served.players, log, served.truth, served.cam)


def test_a_rally_that_starts_after_the_serve_moves_its_start_to_it(tmp_path, played, spotter):
    log = stage(tmp_path, late(played, 8), spotter)
    rally = log.games[0].rallies[0]
    hits = [e for e in rally.events if isinstance(e, Hit)]

    assert [h.player for h in hits] == [p for _, p in played.truth.hits]
    assert abs(hits[0].frame - played.truth.hits[0][0]) <= NEAR
    assert (rally.start_frame, rally.start_t) == (hits[0].frame, hits[0].t)
    assert log.games[0].start_frame == rally.start_frame
    assert rally.end_reason == "net"


def test_a_second_run_of_a_moved_rally_writes_the_same_files(tmp_path, played, spotter):
    stage(tmp_path, late(played, 8), spotter)
    names = ("events.json", "candidates.parquet", "rallies_stage.json")
    once = [(tmp_path / "run" / n).read_bytes() for n in names]

    run_events(tmp_path / "run", played.frames, played.cam, spotter=spotter, log=quiet)

    assert [(tmp_path / "run" / n).read_bytes() for n in names] == once


def test_running_the_stage_twice_writes_the_same_file(tmp_path, played, spotter):
    stage(tmp_path, played, spotter)
    once = (tmp_path / "run" / "events.json").read_bytes()

    run_events(tmp_path / "run", played.frames, played.cam, spotter=spotter, log=print)

    assert (tmp_path / "run" / "events.json").read_bytes() == once


def test_the_rallies_come_from_the_copy_and_the_copy_stays_as_it_was(tmp_path, played, spotter):
    folder = write_run(tmp_path / "run", played)
    copy = (folder / "rallies_stage.json").read_bytes()
    changed = played.log.model_copy(deep=True)
    changed.games[0].rallies[0] = (
        changed.games[0].rallies[0].model_copy(update={"winner_team": "A", "conf": 0.1})
    )
    dump(changed, folder / "events.json")

    run_events(folder, played.frames, played.cam, spotter=spotter, log=quiet)

    rally = load(EventLog, folder / "events.json").games[0].rallies[0]
    assert (rally.winner_team, rally.conf) == ("B", 0.8)
    assert (folder / "rallies_stage.json").read_bytes() == copy


def test_a_run_without_the_copy_is_refused_and_keeps_its_files(tmp_path, played, spotter):
    folder = write_run(tmp_path / "run", played)
    (folder / "rallies_stage.json").unlink()
    before = (folder / "events.json").read_bytes()

    with pytest.raises(FileNotFoundError, match="rallies_stage.json is missing.*rallies stage"):
        run_events(folder, played.frames, played.cam, spotter=spotter, log=quiet)

    assert (folder / "events.json").read_bytes() == before
    assert not (folder / "candidates.parquet").exists()


def test_a_new_ball_track_is_decoded_as_if_the_stage_had_not_run_before(tmp_path, played, spotter):
    """The first track shows a serve that lands out, so an early end. The second shows the
    whole rally."""
    wide = play([Shot("p1", 0.0, (14.0, 9.0), 1.1)], seconds=4.0)
    first = Played(played.frames, wide.ball, played.players, played.log, played.truth, played.cam)
    folder = tmp_path / "again" / "run"
    assert stage(tmp_path / "again", first, spotter).games[0].rallies[0].end_reason == "out"

    BALL.write(played.ball, folder / "ball.parquet")
    run_events(folder, played.frames, played.cam, spotter=spotter, log=print)

    assert load(EventLog, folder / "events.json") == stage(tmp_path / "fresh", played, spotter)


def test_a_win_on_the_players_serve_keeps_serve_won_after_the_events_stage(
    tmp_path, played, spotter
):
    won = played.log.model_copy(deep=True)
    won.games[0].rallies[0] = won.games[0].rallies[0].model_copy(update={"winner_team": "A"})
    served = Played(played.frames, played.ball, played.players, won, played.truth, played.cam)

    picks = select_rallies(stage(tmp_path, served, spotter)).picks

    assert any(p.player_id == "p1" and "serve_won" in p.reasons for p in picks)


def test_a_rally_that_ends_before_the_ball_dies_keeps_its_end(tmp_path, played, spotter):
    third, _ = played.truth.hits[2]
    cut = played.log.model_copy(deep=True)
    rally = cut.games[0].rallies[0]
    end = third + 5
    cut.games[0].rallies[0] = rally.model_copy(
        update={"end_frame": end, "end_t": float(played.frames.column("t")[end].as_py())}
    )
    short = Played(played.frames, played.ball, played.players, cut, played.truth, played.cam)

    found = stage(tmp_path, short, spotter).games[0].rallies[0]

    assert found.end_frame == end
    assert all(found.start_frame <= e.frame <= found.end_frame for e in found.events)
    assert all(found.start_t <= e.t <= found.end_t for e in found.events)
    assert not any(isinstance(e, Net) for e in found.events)


def test_without_players_every_hitter_is_null_with_lower_conf(
    tmp_path, played, spotter, monkeypatch
):
    """The candidates are written by hand: every real hit and bounce, at the same probability in
    both runs. Only a run with players says who hit."""

    def written(self, ball, view, wrists: Wrists | None, spans) -> list[Candidate]:
        times = column(ball, "t")
        found = []
        for frame, player in played.truth.hits:
            a, b, c, d = (float(p == player) for p in PLAYER_IDS)
            hitter = None if wrists is None else (a, b, c, d)
            found.append(Candidate(frame, float(times[frame]), 0.9, 0.0, 0.0, hitter, None))
        for frame, _ in played.truth.bounces:
            found.append(Candidate(frame, float(times[frame]), 0.0, 0.9, 0.0, None, None))
        return sorted(found, key=lambda c: c.frame)

    monkeypatch.setattr(TrainedSpotter, "spot", written)
    named = stage(tmp_path / "named", played, spotter).games[0].rallies[0]
    blind = stage(tmp_path / "blind", played, spotter, players=False).games[0].rallies[0]

    hits = {e.frame: e for e in named.events if isinstance(e, Hit)}
    blind_hits = [e for e in blind.events if isinstance(e, Hit)]
    assert [(f, h.player) for f, h in hits.items()] == played.truth.hits
    assert [h.frame for h in blind_hits] == list(hits)
    assert all(h.player is None and h.conf < hits[h.frame].conf for h in blind_hits)


def test_without_a_camera_bounces_have_no_position_and_no_in(tmp_path, spotter):
    """With a camera this serve is out."""
    wide = play([Shot("p1", 0.0, (14.0, 9.0), 1.1)], seconds=2.5)
    log = stage(tmp_path, wide, spotter, camera=False)
    bounces = [e for e in log.games[0].rallies[0].events if isinstance(e, Bounce)]

    assert log.camera is None
    assert bounces
    assert all(b.court_xy is None and b.in_ is None for b in bounces)
    assert log.games[0].rallies[0].end_reason is None


def test_a_net_touch_ends_the_rally_without_a_camera_too(tmp_path, played, spotter):
    """The ball stops at the net, and its motion alone shows that."""
    rally = stage(tmp_path, played, spotter, camera=False).games[0].rallies[0]

    assert isinstance(rally.events[-1], Net)
    assert rally.end_reason == "net"


def test_a_serve_into_the_wrong_box_is_out(tmp_path, spotter):
    wide = play([Shot("p1", 0.0, (14.0, 9.0), 1.1)], seconds=2.5)
    rally = stage(tmp_path, wide, spotter).games[0].rallies[0]
    bounces = [e for e in rally.events if isinstance(e, Bounce)]

    assert bounces[0].in_ is False
    assert rally.end_reason == "out"
    assert rally.events[-1] is bounces[0]
    assert abs(bounces[0].frame - wide.truth.bounces[0][0]) <= NEAR


def test_an_unreturned_serve_bounces_twice(tmp_path, spotter):
    ace = play([Shot("p1", 0.0, (6.0, 12.0), 1.1)], seconds=2.5)
    rally = stage(tmp_path, ace, spotter).games[0].rallies[0]
    bounces = [e for e in rally.events if isinstance(e, Bounce)]

    # The second bounce is past the far baseline. It isn't a shot's first, so the lines judge it.
    assert [b.in_ for b in bounces] == [True, False]
    assert rally.end_reason == "double_bounce"
    assert rally.events[-1] is bounces[1]
    assert abs(bounces[1].frame - ace.truth.bounces[1][0]) <= NEAR


@pytest.mark.parametrize(
    ("shots", "seconds", "reason"),
    [
        (SERVE_RETURN_THIRD_NET, 4.0, "net"),
        ([Shot("p1", 0.0, (14.0, 9.0), 1.1)], 2.5, "out"),
        ([Shot("p1", 0.0, (6.0, 12.0), 1.1)], 2.5, "double_bounce"),
    ],
    ids=["third shot in the net", "serve in the wrong box", "ace"],
)
def test_the_viterbi_decoder_reads_made_up_rallies_and_a_second_run_agrees(
    tmp_path, spotter, shots, seconds, reason
):
    real = play(shots, seconds=seconds)
    folder = write_run(tmp_path / "run", real)

    def run() -> bytes:
        run_events(folder, real.frames, real.cam, spotter=spotter, log=quiet)
        return (folder / "events.json").read_bytes()

    once = run()
    rally = load(EventLog, folder / "events.json").games[0].rallies[0]
    hits = [e for e in rally.events if isinstance(e, Hit)]

    assert [h.player for h in hits] == [p for _, p in real.truth.hits]
    assert all(abs(h.frame - f) <= NEAR for h, (f, _) in zip(hits, real.truth.hits, strict=True))
    assert rally.end_reason == reason
    before = real.log.games[0].rallies[0]
    assert (rally.winner_team, rally.winner_source) == (before.winner_team, before.winner_source)
    assert run() == once


def test_a_video_size_other_than_the_calibrations_is_refused(tmp_path, played, spotter):
    folder = write_run(tmp_path / "run", played)

    with pytest.raises(ValueError, match="calibrated at 1920x1080"):
        run_events(
            folder, played.frames, played.cam, spotter=spotter, video_size=(1280, 720), log=print
        )
    assert not (folder / "candidates.parquet").exists()


def test_the_wall_rule_changes_only_the_ending_it_reads(tmp_path, played, spotter, monkeypatch):
    """p1's third shot flies over the far baseline and nobody can place its touch. The candidates
    are written by hand. Without the rule the file is the same as from a stage that has none."""
    shots = [*SERVE_RETURN_THIRD_NET[:2], Shot("p1", 2.7, (12.0, -20.0), 1.6)]
    long = play(shots, seconds=4.0)
    frame = long.truth.hits[2][0] + 36

    def written(self, ball, view, wrists, spans) -> list[Candidate]:
        t = column(ball, "t")
        hits = [
            Candidate(f, float(t[f]), 0.9, 0.0, 0.0, tuple(float(p == q) for q in PLAYER_IDS), None)  # type: ignore[arg-type]
            for f, p in long.truth.hits
        ]
        bounces = [
            Candidate(f, float(t[f]), 0.0, 0.9, 0.0, None, None)
            for f in [*(f for f, _ in long.truth.bounces[:2]), frame]
        ]
        return sorted([*hits, *bounces], key=lambda c: c.frame)

    monkeypatch.setattr(TrainedSpotter, "spot", written)
    folder = write_run(tmp_path / "run", long)

    def run(**option) -> tuple[bytes, EventLog]:
        log = run_events(folder, long.frames, long.cam, spotter=spotter, log=quiet, **option)
        return (folder / "events.json").read_bytes(), log

    plain, before = run()
    off, _ = run(wall_rule=None)
    _, after = run(wall_rule=WallRule())

    assert off == plain
    assert before.games[0].rallies[0].end_reason is None
    rally = after.games[0].rallies[0]
    assert rally.end_reason == "out" and rally.events[-1].frame == frame
    after.games[0].rallies[0] = rally.model_copy(update={"end_reason": None})
    assert after == before
