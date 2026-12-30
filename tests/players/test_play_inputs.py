"""What the rally model reads of each moment (#340)."""

from dataclasses import replace

import numpy as np
import pyarrow as pa
import pytest

from dinkdata.players.flights import net_sides
from dinkdata.players.play_inputs import HitsSeen, PlayInputs, input_names, play_inputs
from dinkdata.players.serve_time import BallSeen
from tests.court.cameras import SETUPS, looking_at
from tests.players.test_flights import NEAR_SERVER, flight_path, seen

CAMERA = looking_at(**SETUPS["dtl_high"])
WINDOWS = (1.0, 3.0)
NOBODY = pa.table(
    {
        "frame": pa.array([], pa.int64()),
        "t": pa.array([], pa.float64()),
        "track_id": pa.array([], pa.int32()),
        "foot_court": pa.array([], pa.list_(pa.float32())),
    }
)


def people(*tracks) -> pa.Table:
    """players.parquet's columns for tracks given as functions from time to a foot point. A track
    that gives None at a time isn't in view then."""
    rows = [
        (n, float(t), k, foot)
        for n, t in enumerate(np.arange(0, 60, 0.1))
        for k, track in enumerate(tracks)
        if (foot := track(t)) is not None
    ]
    frame, t, track_id, foot = zip(*rows, strict=True)
    return pa.table({"frame": frame, "t": t, "track_id": track_id, "foot_court": foot})


def standing(x: float, y: float):
    return lambda t: (x, y)


def at(inputs: PlayInputs, name: str, t: float) -> float:
    row = int(np.argmin(np.abs(inputs.t - t)))
    assert inputs.t[row] == pytest.approx(t, abs=0.051)
    return float(inputs.values[row, inputs.names.index(name)])


def inputs(ball: BallSeen | None = None, table: pa.Table = NOBODY, hits=None) -> PlayInputs:
    ball = ball if ball is not None else seen(CAMERA, flight_path(NEAR_SERVER, (5.0, 8.0), 20.0))
    return play_inputs(ball, CAMERA, table, hits, windows=WINDOWS)


def test_there_is_a_moment_every_tenth_of_a_second_of_the_recording():
    ball = seen(CAMERA, flight_path(NEAR_SERVER, (5.0, 8.0), 20.0))
    dropped = (ball.clock_t < 100) | (ball.clock_t > 140)
    ball = replace(ball, clock_t=ball.clock_t[dropped], clock_frame=np.arange(dropped.sum()))
    got = inputs(ball)
    assert got.t[0] == ball.clock_t[0]
    assert np.diff(got.t) == pytest.approx(0.1)
    assert ball.clock_t[-1] - 0.1 < got.t[-1] <= ball.clock_t[-1]
    assert got.values.shape == (len(got.t), len(input_names(WINDOWS)))


def test_the_ball_is_seen_in_its_share_of_the_frames_before_and_after():
    got = inputs()  # in view from 20 to 21 s
    assert at(got, "ball_seen_after_1s", 20.0) == pytest.approx(1.0, abs=0.05)
    assert at(got, "ball_seen_after_3s", 20.0) == pytest.approx(1 / 3, abs=0.03)
    assert at(got, "ball_seen_before_1s", 20.0) == pytest.approx(0.0, abs=0.05)
    assert at(got, "ball_seen_before_1s", 21.0) == pytest.approx(1.0, abs=0.05)


def test_frames_the_recording_dropped_do_not_count_as_a_lost_ball():
    ball = seen(CAMERA, flight_path(NEAR_SERVER, (5.0, 8.0), 20.0))
    kept = (ball.clock_t <= 20.5) | (ball.clock_t > 21.0)
    shown = ball.t <= 20.5
    ball = BallSeen(
        *(a[shown] for a in (ball.frame, ball.t, ball.x, ball.y)),
        clock_frame=np.arange(kept.sum()),
        clock_t=ball.clock_t[kept],
    )
    assert at(inputs(ball), "ball_seen_after_1s", 20.0) == pytest.approx(1.0, abs=0.05)


def test_a_ball_that_flies_moves_more_than_one_that_lies_still():
    still = [(t, 10.0, 30.0, 0.1) for t in np.arange(40, 42, 1 / 30)]
    got = inputs(seen(CAMERA, flight_path(NEAR_SERVER, (5.0, 8.0), 20.0), still))
    for name in ("ball_speed_after_1s", "ball_spread_after_1s"):
        assert at(got, name, 20.0) > 0.05
        assert at(got, name, 40.5) == pytest.approx(0.0, abs=1e-6)
        assert np.isnan(at(got, name, 50.0))


def test_a_trip_over_the_net_counts_in_the_windows_that_hold_its_start():
    got = inputs()
    assert at(got, "trips_after_1s", 19.8) == 1
    assert at(got, "trips_after_1s", 17.5) == 0
    assert at(got, "trips_after_3s", 17.5) == 1
    assert at(got, "trips_before_3s", 22.0) == 1
    assert at(got, "to_next_trip_s", 19.0) == pytest.approx(1.0, abs=0.5)
    assert np.isnan(at(got, "to_next_trip_s", 10.0))
    assert np.isnan(at(got, "since_trip_s", 30.0))


@pytest.mark.parametrize("setup", SETUPS)
def test_a_shot_from_mid_court_changes_sides_without_a_trip_from_the_back(setup):
    camera = looking_at(**SETUPS[setup])
    shot = [(10 + k / 30, 10.0, 34 - 22 * k / 15, 0.5 + 5 * k / 15) for k in range(16)]
    ball = seen(camera, shot)
    near, far = net_sides(ball, camera)
    assert near[0] and far[-1]
    got = play_inputs(ball, camera, NOBODY, windows=WINDOWS)
    assert at(got, "sides_after_1s", 9.9) == 1
    if setup != "dtl_low":  # there a low ball in mid-court looks like one at the baseline
        assert at(got, "trips_after_1s", 9.9) == 0


@pytest.mark.parametrize("setup", SETUPS)
def test_a_ball_in_line_with_the_net_is_on_neither_side(setup):
    """The same sight line fits a ball in front of the net and a low one behind it."""
    camera = looking_at(**SETUPS[setup])
    near, far = net_sides(seen(camera, [(10.0, 10.0, 22.5, 2.0)]), camera)
    assert not near[0] and not far[0]


def test_players_are_read_by_place_on_each_half():
    table = people(standing(15, 45), standing(5, 30), standing(5, -2), standing(15, 14))
    got = inputs(table=table)
    assert at(got, "near_seen_before_1s", 30) == 2
    assert at(got, "near_front_ft_before_1s", 30) == pytest.approx(8)
    assert at(got, "near_back_ft_before_1s", 30) == pytest.approx(23)
    assert at(got, "far_front_ft_after_3s", 30) == pytest.approx(8)
    assert at(got, "far_back_ft_after_3s", 30) == pytest.approx(24)


def test_a_player_out_of_view_is_an_input_like_any_other():
    table = people(standing(5, -2), standing(15, 14))
    got = inputs(table=table)
    assert at(got, "near_seen_after_1s", 30) == 0
    assert np.isnan(at(got, "near_back_ft_after_1s", 30))
    assert at(got, "far_seen_after_1s", 30) == 2


def test_a_sampled_frame_with_nobody_in_it_counts_as_no_players():
    """players.parquet has no row for such a frame, so only the recording's clock shows it."""

    def leaves(x: float, y: float):
        return lambda t: (x, y) if t < 30 or t > 40 else None

    got = inputs(table=people(leaves(5, 40), leaves(15, 40)))
    assert at(got, "near_seen_before_1s", 29) == 2
    assert at(got, "near_seen_after_1s", 35) == 0
    assert at(got, "near_seen_after_1s", 29.5) == pytest.approx(1, abs=0.2)
    assert np.isnan(at(got, "near_back_ft_after_1s", 35))
    assert at(got, "near_back_ft_after_1s", 29.5) == pytest.approx(18)


def test_a_recording_with_nobody_in_it_has_no_players_at_any_moment():
    assert at(inputs(), "far_seen_before_3s", 50) == 0


def test_a_running_player_is_faster_than_a_standing_one():
    runs = people(lambda t: (5.0, 40 - 8 * (t - 30) if 30 <= t <= 31 else 40.0), standing(15, 10))
    got = inputs(table=runs)
    assert at(got, "near_speed_ft_s_after_1s", 30.0) > 3
    assert at(got, "far_speed_ft_s_after_1s", 30.0) == pytest.approx(0, abs=1e-3)


def test_a_track_seen_once_has_no_speed():
    got = inputs(table=people(lambda t: (5.0, 40.0) if abs(t - 30) < 0.05 else None))
    assert np.isnan(at(got, "near_speed_ft_s_after_1s", 29.5))


def hits(times, halves) -> HitsSeen:
    ball = seen(CAMERA, flight_path(NEAR_SERVER, (5.0, 8.0), 20.0))
    p = np.zeros(len(ball.clock_t))
    p[np.searchsorted(ball.clock_t, times)] = 0.9
    p[ball.clock_t > 200] = np.nan
    return HitsSeen(ball.clock_t, p, np.array(times), tuple(halves))


def test_hits_give_their_count_their_rhythm_and_their_changes_of_side():
    got = inputs(hits=hits([20.0, 21.0, 22.5], ["near", "far", "far"]))
    assert at(got, "hits_after_3s", 19.9) == 3
    assert at(got, "hits_after_1s", 19.9) == 1
    assert at(got, "hit_sides_after_3s", 19.9) == 1
    assert at(got, "since_hit_s", 21.5) == pytest.approx(0.5, abs=0.05)
    assert at(got, "to_next_hit_s", 21.5) == pytest.approx(1.0, abs=0.05)
    assert at(got, "between_hits_s", 21.5) == pytest.approx(1.5, abs=0.01)
    assert at(got, "hit_p_after_1s", 19.9) == pytest.approx(0.9 / 30, rel=0.1)


def test_a_hit_from_an_unknown_side_is_no_change_of_side():
    got = inputs(hits=hits([20.0, 21.0, 22.0], ["near", None, "near"]))
    assert at(got, "hit_sides_after_3s", 19.9) == 0


def test_frames_the_spotter_could_not_judge_are_missing_and_not_quiet():
    got = inputs(hits=hits([20.0], ["near"]))
    assert np.isnan(at(got, "hit_p_after_1s", 220.0))
    assert at(got, "hit_p_after_1s", 100.0) == 0


def test_without_hits_every_input_about_them_is_missing():
    got = inputs()
    about = [k for k, name in enumerate(got.names) if "hit" in name]
    assert len(about) == 15
    assert np.isnan(got.values[:, about]).all()


def test_no_input_tells_the_line_up_the_camera_or_a_name():
    words = " ".join(input_names(WINDOWS))
    for forbidden in ("serve", "setup", "camera", "p1", "score", "formation"):
        assert forbidden not in words
