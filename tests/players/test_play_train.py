"""The rally model on silver, with each camera left out in turn (#340). Every game is made up."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dinkdata.contracts.candidates import CANDIDATES, CandidateRow
from dinkdata.contracts.game_log import Rally
from dinkdata.players.flights import find_flights
from dinkdata.players.play_examples import Stretch
from dinkdata.players.play_inputs import HitsSeen
from dinkdata.players.play_model import SETTINGS, PlayConfig
from dinkdata.players.play_train import (
    Count,
    PlayGame,
    PlayTrainError,
    choose,
    count,
    count_today,
    fit,
    leave_out,
    pick,
    read_games,
    table,
    today,
)
from dinkdata.players.rallies import serve_calls
from tests.court.cameras import SETUPS, looking_at
from tests.events.silver import RUN_ID, SilverBucket, four_player_game, video_id
from tests.players.test_ball_serves import players
from tests.players.test_flights import CLOCK, FAR_SERVER, NEAR_SERVER, flight_path, seen
from tests.players.test_play_examples import rally
from tests.players.test_rallies import call

CAMERA = looking_at(**SETUPS["dtl_high"])
FAST = PlayConfig(rounds=20, leaves=7, leaf_moments=5, at_least=0.5, join_s=1.0)
STARTS = [20.0 * n for n in range(1, 11)]
"""When the ten rallies of a made-up game start. Each lasts 8 s."""


def shots(start: float):
    """The ball goes from one baseline to the other, a trip every 2 s."""
    there, back = (NEAR_SERVER, (5.0, 2.0)), (FAR_SERVER, (14.0, 42.0))
    return [flight_path(*(back if n % 2 else there), start + 2 * n) for n in range(4)]


def made_up_game(camera_id: str, *, missed: int = 5, hits: bool = True) -> PlayGame:
    """Ten rallies. The line-up of one is missed. Between two rallies somebody sends the ball over
    the net, while the players happen to stand as for a serve."""
    sent = STARTS[2] + 13
    back = flight_path(FAR_SERVER, (14.0, 42.0), sent)
    ball = seen(CAMERA, back, *(path for start in STARTS for path in shots(start)))
    sides = ["right", "left"]  # one server who always serves from one side is a drill
    calls = [call(t, "p1", sides[n % 2]) for n, t in enumerate(STARTS) if n != missed]
    calls = sorted([*calls, call(sent, "p3")], key=lambda c: c.t)
    calls = [replace(c, frame=int(np.searchsorted(CLOCK, c.t - 1e-6))) for c in calls]
    seen_players = players(
        150, {"p1": NEAR_SERVER, "p3": (5.0, -2.0), "p4": (15.0, 14.0)}, seconds=290
    )
    ids = pa.array([int(p[1]) for p in seen_players.column("player_id").to_pylist()], pa.int32())
    seen_players = seen_players.append_column("track_id", ids)
    labelled = [rally(t, t + 7.5) for t in STARTS]
    said = HitsSeen(CLOCK, np.zeros(len(CLOCK)), np.array(STARTS), ("near",) * len(STARTS))
    return PlayGame.of(
        camera_id, "dtl_high", CAMERA, ball, seen_players, calls, Stretch.of([labelled]),
        said if hits else None,
    )  # fmt: skip


@pytest.fixture(scope="module")
def games() -> list[PlayGame]:
    return [made_up_game(f"c_{n}", missed=n + 3) for n in range(3)]


def test_there_are_32_settings_and_the_first_is_the_simplest():
    assert len(SETTINGS) == len(set(SETTINGS)) == 32
    first = SETTINGS[0]
    assert (first.rounds, first.leaves, first.windows) == (100, 7, (1.0, 3.0))
    assert (first.at_least, first.join_s) == (0.4, 1.0)


def test_the_model_finds_the_rally_without_a_line_up_and_drops_the_ball_sent_back(games):
    model = fit(games[1:], FAST)
    before, after = count_today(games[0]), count(games[0], model)
    assert (before.labelled, after.labelled) == (10, 10)
    assert after.found == 10
    assert (before.false, after.false) == (1, 0)
    assert after.unknown_server == 1


def test_games_without_hits_can_be_judged_to_try_the_code():
    without = [made_up_game(f"c_{n}", hits=False) for n in range(2)]
    model = fit(without[1:], FAST)
    assert not any("hit" in model.trees.names[k] for k in model.trees.used)
    assert count(without[0], model).found == 10


def test_the_same_games_and_settings_give_the_same_probabilities(games):
    one, two = (fit(games[1:], FAST).trees.judge(games[0].inputs(FAST.windows)) for _ in range(2))
    assert np.array_equal(one, two)


def test_no_camera_is_judged_by_a_model_that_saw_it(games, monkeypatch):
    from dinkdata.players import play_train

    taught: list[set[str]] = []
    real = play_train.fit

    def spy(some, config):
        taught.append({g.camera_id for g in some})
        return real(some, config)

    monkeypatch.setattr(play_train, "fit", spy)
    rows = leave_out(games, [FAST])
    assert sorted(rows) == ["c_0", "c_1", "c_2"]
    assert {frozenset(t) for t in taught} == {
        frozenset({"c_1", "c_2"}), frozenset({"c_0", "c_2"}), frozenset({"c_0", "c_1"}),
    }  # fmt: skip


def test_the_choice_for_a_camera_never_reads_that_camera(games):
    """Its labels change, and what the others pick for it doesn't."""
    small = [FAST, replace(FAST, at_least=0.7)]
    chosen = choose(games, small)
    stripped = replace(games[0], stretch=Stretch.of([[rally(20, 27.5), rally(40, 47.5)]]))
    again = choose([stripped, *games[1:]], small)
    assert chosen.picks["c_0"] == again.picks["c_0"]
    assert set(chosen.picks) == set(chosen.left_out) == {"c_0", "c_1", "c_2"}
    assert chosen.final in small


def test_nothing_is_picked_without_the_hits(games):
    with pytest.raises(PlayTrainError, match="hits"):
        choose([*games[1:], made_up_game("c_0", hits=False)], [FAST])


def test_leaving_a_camera_out_twice_needs_three(games):
    with pytest.raises(PlayTrainError, match="3 cameras"):
        choose(games[:2], [FAST])


def test_the_table_has_a_row_for_each_camera_each_setup_and_all():
    count_a, count_b = Count(14, 12, 3, unknown_server=2), Count(14, 14, 0)
    text = table([("c_a", "dtl_low", count_a, count_b), ("c_b", "diagonal", count_b, count_b)])
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in text.splitlines()[2:]]
    assert [r[0] for r in rows] == ["1", "2", "all", "dtl_low", "diagonal"]
    assert rows[0][1:6] == ["dtl_low", "12 of 14", "14 of 14", "3 (20.0%)", "0 (0.0%)"]
    assert rows[2][2:6] == ["26 of 28", "28 of 28", "3 (10.3%)", "0 (0.0%)"]
    assert "c_a" not in text


def counted(found: int, false: int) -> Count:
    return Count(labelled=20, found=found, false=false)


def test_the_pick_has_the_most_found_minus_false():
    a, b, c = SETTINGS[:3]
    rows = {a: counted(15, 3), b: counted(18, 4), c: counted(16, 4)}
    assert pick(rows, counted(15, 5)) == b


def test_a_setting_worse_than_today_on_either_count_is_not_picked():
    a, b, c = SETTINGS[:3]
    rows = {a: counted(14, 0), b: counted(20, 6), c: counted(15, 4)}
    assert pick(rows, counted(15, 5)) == c
    assert pick({a: rows[a], b: rows[b]}, counted(15, 5)) is None


def test_a_setting_that_only_equals_today_is_not_picked():
    assert pick({SETTINGS[0]: counted(15, 5)}, counted(15, 5)) is None


def test_a_tie_takes_fewer_false_rallies_and_then_the_simpler_setting():
    a, b, c = SETTINGS[0], SETTINGS[1], SETTINGS[-1]
    assert pick({a: counted(17, 3), c: counted(16, 2)}, counted(10, 9)) == c
    assert pick({c: counted(16, 2), b: counted(16, 2), a: counted(16, 2)}, counted(10, 9)) == a


def judged(games_: PlayGame, *run: Rally) -> Count:
    return Count.of(games_.stretch, list(run))


def test_a_run_rally_is_false_only_where_the_labels_know():
    labelled = [rally(20, 28), rally(40, 48), rally(60, 68)]
    game = replace(made_up_game("c_0"), stretch=Stretch.of([labelled], clips=[(50.0, 51.0)]))
    run = [rally(21, 28), rally(33, 36), rally(41, 48), rally(52, 55), rally(61, 66), rally(90, 95)]
    got = judged(game, *run)
    assert (got.labelled, got.found, got.false) == (3, 3, 1)
    assert got.false_share == pytest.approx(1 / 4)


def test_a_rally_that_swallows_the_next_one_finds_one_and_is_counted():
    game = replace(made_up_game("c_0"), stretch=Stretch.of([[rally(20, 28), rally(40, 48)]]))
    got = judged(game, rally(20, 48))
    assert (got.found, got.false, got.swallowed, got.unseen) == (1, 0, 1, 0)


def test_a_labelled_rally_the_run_overlaps_is_not_unseen_even_when_its_serve_is_far_off():
    game = replace(made_up_game("c_0"), stretch=Stretch.of([[rally(20, 28), rally(40, 48)]]))
    got = judged(game, rally(25, 28))
    assert (got.found, got.unseen, got.false, got.beside) == (0, 1, 1, 0)


def test_counts_add_up():
    total = sum([counted(3, 1), counted(4, 2)], Count())
    assert (total.labelled, total.found, total.false) == (40, 7, 3)


@pytest.fixture
def bucket(tmp_path) -> SilverBucket:
    made = SilverBucket(tmp_path)
    for n in range(2):
        played = four_player_game(n)
        made.game(video_id(n), played, camera_id=f"c_{n:016x}")
        made.silver(played.silver_for(video_id(n)))
    return made


def test_a_game_is_read_with_its_labels_and_what_the_run_saw(bucket):
    clips = {video_id(0): [], video_id(1): [(0.0, 100.0)]}
    first, second = read_games(bucket.folder, RUN_ID, clips, log=lambda _: None)
    assert first.camera_id == "c_" + "0" * 16
    assert len(first.stretch.rallies) == 4
    assert len(first.stretch.quiet) == 3 and not second.stretch.quiet
    assert first.hits is None
    assert today(first) is not None


def test_a_game_nobody_gave_clips_for_stops_the_reading(bucket):
    """Its gaps could hold a skipped rally, and would teach the model that it is none."""
    with pytest.raises(PlayTrainError, match="clips"):
        read_games(bucket.folder, RUN_ID, {video_id(0): []}, log=lambda _: None)


def test_a_game_that_is_no_train_game_is_never_read(bucket):
    played = four_player_game(7)
    bucket.game(video_id(7), played, split="dev", camera_id="c_" + "7" * 16)
    bucket.silver(played.silver_for(video_id(7)))
    with pytest.raises(ValueError, match="dev split"):
        read_games(bucket.folder, RUN_ID, {video_id(n): [] for n in (0, 1, 7)})


def test_labels_from_another_copy_of_the_video_stop_the_reading(bucket):
    played = four_player_game(0)
    log = played.silver_for(video_id(0))
    moved = log.games[0].rallies[0]
    log.games[0].rallies[0] = moved.model_copy(update={"end_t": moved.end_t + 0.3})
    bucket.silver(log, version=2)
    with pytest.raises(PlayTrainError, match="doesn't match"):
        read_games(bucket.folder, RUN_ID, {video_id(0): [], video_id(1): []}, log=lambda _: None)


def test_the_flights_and_the_serves_are_the_rallies_stages_own(bucket):
    (game, _) = read_games(
        bucket.folder, RUN_ID, {video_id(0): [], video_id(1): []}, log=lambda _: None
    )
    assert list(game.flights) == find_flights(game.ball, game.camera)
    found = serve_calls(four_player_game(0).players, game.ball, game.flights)
    assert [c.t for r in game.runs for c in r.calls] == [c.t for c in found]


CLIPS = {video_id(0): [], video_id(1): []}


def write_hits(folder: Path, n: int, *, taught: int, run: str = RUN_ID) -> None:
    """The files a spotter that learned from game `taught` leaves for game `n`."""
    to = folder / video_id(n)
    to.mkdir(parents=True)
    ball = four_player_game(n).ball.select(["frame", "t"])
    pq.write_table(
        ball.append_column("p_hit", pa.array(np.full(len(ball), 0.2))), to / "hits.parquet"
    )
    row = CandidateRow(
        frame=30, t=ball["t"][30].as_py(), conf=0.9, p_hit=0.9, p_bounce=0, p_net=0,
        hitter=(0.97, 0.01, 0.01, 0.01),
    )  # fmt: skip
    CANDIDATES.write(CANDIDATES.table([row]), to / "candidates.parquet")
    learned = [{"video_id": video_id(taught), "camera": f"c_{taught:016x} v1"}]
    record = {"config": {"run": run}, "games": learned}
    (to / "training.json").write_text(json.dumps(record))


def test_each_game_gets_the_hits_of_a_spotter_that_never_saw_it(bucket, tmp_path):
    for n in range(2):
        write_hits(tmp_path / "hits", n, taught=1 - n)
    games = read_games(bucket.folder, RUN_ID, CLIPS, tmp_path / "hits", log=lambda _: None)
    for game in games:
        assert game.hits is not None
        assert game.hits.p == pytest.approx(0.2)
        assert game.hits.hit_half == ("near",)


@pytest.mark.parametrize("wrong", [{"taught": 0}, {"taught": 1, "run": "another-run"}])
def test_hits_of_a_spotter_that_saw_the_game_or_another_run_are_refused(bucket, tmp_path, wrong):
    write_hits(tmp_path / "hits", 0, **wrong)
    write_hits(tmp_path / "hits", 1, taught=0)
    with pytest.raises(PlayTrainError, match="spotter"):
        read_games(bucket.folder, RUN_ID, CLIPS, tmp_path / "hits", log=lambda _: None)


def test_hits_of_a_spotter_that_saw_the_camera_are_refused(bucket, tmp_path):
    write_hits(tmp_path / "hits", 0, taught=1)
    write_hits(tmp_path / "hits", 1, taught=0)
    path = tmp_path / "hits" / video_id(0) / "training.json"
    record = json.loads(path.read_text())
    record["games"][0]["camera"] = f"c_{0:016x} v2"
    path.write_text(json.dumps(record))
    with pytest.raises(PlayTrainError, match="camera"):
        read_games(bucket.folder, RUN_ID, CLIPS, tmp_path / "hits", log=lambda _: None)


def test_a_game_whose_hits_are_not_finished_stops_the_reading(bucket, tmp_path):
    """training.json is written last."""
    for n in range(2):
        write_hits(tmp_path / "hits", n, taught=1 - n)
    (tmp_path / "hits" / video_id(1) / "training.json").unlink()
    with pytest.raises(PlayTrainError, match="not finished"):
        read_games(bucket.folder, RUN_ID, CLIPS, tmp_path / "hits", log=lambda _: None)
