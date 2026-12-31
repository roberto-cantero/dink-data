"""The reel marker's path from players.parquet (DESIGN 3.3)."""

import numpy as np
import pytest

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.highlights import Clip, Reel
from dinkdata.contracts.players import KEYPOINTS, PlayerRow, players_table
from dinkdata.court.floor import court_to_image, image_to_court
from dinkdata.highlights.markers import (
    ANKLE_HEIGHT_FT,
    MAX_GAP_S,
    MAX_MOVE_FT,
    foot_path,
    marker_at,
    marker_tracks,
)
from dinkdata.players.foot import L_ANKLE, L_HIP, L_SHOULDER, R_ANKLE, R_HIP, R_SHOULDER
from tests.court.cameras import BARREL, HEIGHT, SETUPS, WIDTH, calibration, looking_at
from tests.fixtures.player_rows import row

CAM = looking_at(**SETUPS["dtl_low"], **BARREL)
SIZE = (WIDTH, HEIGHT)


def pixel(cam: CameraCalibration, *point: float) -> tuple[float, float]:
    x, y = court_to_image(cam, np.array([point]), video_size=SIZE)[0].tolist()
    return x, y


def with_keypoints(
    box: tuple[float, float, float, float], found: dict[int, tuple[float, float]]
) -> PlayerRow:
    keypoints = [(*found[k], 0.9) if k in found else (0.0, 0.0, 0.0) for k in range(KEYPOINTS)]
    return row(0.5, "p1", box).model_copy(update={"keypoints": keypoints})


def reel(*spans: tuple[float, float]) -> Reel:
    clips = [
        Clip(
            id=f"g1_p1_c{n}",
            rally_id=f"g1_r{n}",
            start_t=a,
            end_t=b,
            reasons=["long_rally"],
            score=1.0,
        )  # fmt: skip
        for n, (a, b) in enumerate(spans, start=1)
    ]
    return Reel(game_id="g1", player_id="p1", clips=clips, mp4=None)


def test_the_marker_follows_the_players_foot_point_inside_each_clip():
    table = players_table(
        [
            row(0.5, "p1", (10, 10, 30, 50)),
            row(1.0, "p1", (20, 10, 40, 60)),
            row(1.0, "p2", (100, 10, 120, 60), track=2),
            row(2.5, "p1", (50, 10, 70, 60)),
            row(9.0, "p1", (0, 0, 5, 5)),
        ]
    )
    tracks = marker_tracks(table, reel((0.8, 3.0)), camera=CAM)
    assert tracks == {"g1_p1_c1": [(0.5, 20.0, 50.0), (1.0, 30.0, 60.0), (2.5, 60.0, 60.0)]}


def test_a_clip_where_the_player_is_never_seen_gets_no_marker():
    table = players_table([row(0.5, "p2", (10, 10, 30, 50))])
    assert marker_tracks(table, reel((0.0, 3.0)), camera=CAM) == {}


def test_a_row_before_the_clip_with_no_foot_point_leaves_the_marker_on_the_last_one():
    # The 0.7 s box touches the bottom edge and has no hips, so it has no foot point.
    table = players_table([row(0.5, "p1", (10, 10, 30, 50)), row(0.7, "p1", (10, 900, 30, 1080))])
    tracks = marker_tracks(table, reel((0.8, 3.0)), camera=CAM)
    assert tracks == {"g1_p1_c1": [(0.5, 20.0, 50.0)]}


def test_the_marker_on_a_frame_is_the_last_foot_point_at_or_before_it():
    table = players_table(
        [
            row(0.5, "p1", (10, 10, 30, 50)),
            row(1.0, "p1", (20, 10, 40, 60)),
            row(1.0, "p2", (100, 10, 120, 60), track=2),
        ]
    )
    path = foot_path(table, "p1", camera=CAM)
    assert [(p.frame, p.x, p.y) for p in path] == [(5, 20.0, 50.0), (10, 30.0, 60.0)]
    assert marker_at(path, 4) is None
    assert marker_at(path, 5) == path[0]
    assert marker_at(path, 9) == path[0]
    assert marker_at(path, 400) == path[1]


@pytest.mark.parametrize("setup", list(SETUPS))
@pytest.mark.parametrize("spot", [(4.0, -1.0), (15.0, 14.0), (5.0, 30.0), (14.0, 43.0)])
def test_the_marker_is_on_the_floor_below_the_ankles(setup, spot):
    cam = looking_at(**SETUPS[setup], **BARREL)
    ankles = {
        L_ANKLE: pixel(cam, *spot, ANKLE_HEIGHT_FT),
        R_ANKLE: pixel(cam, *spot, ANKLE_HEIGHT_FT),
    }
    x, y = ankles[L_ANKLE]
    table = players_table([with_keypoints((x - 20, y - 100, x + 20, y + 5), ankles)])
    (point,) = foot_path(table, "p1", camera=cam)
    assert (point.x, point.y) == pytest.approx(pixel(cam, *spot), abs=0.05)


def test_on_a_low_camera_the_ankles_of_a_far_player_read_as_feet_too_far_away():
    """Why the marker moves down: read as floor points, they are past eval's 3 ft reach."""
    ankles = np.array([pixel(CAM, 5.0, -1.0, ANKLE_HEIGHT_FT)])
    read = image_to_court(CAM, ankles, video_size=SIZE)[0]
    assert np.linalg.norm(read - (5.0, -1.0)) > 3.0


def test_a_foot_point_from_the_hips_stays_where_it_is():
    found = {L_SHOULDER: (900.0, 700.0), R_SHOULDER: (940.0, 700.0),
             L_HIP: (900.0, 800.0), R_HIP: (940.0, 800.0),
             L_ANKLE: (900.0, 1075.0), R_ANKLE: (940.0, 1075.0)}  # fmt: skip
    table = players_table([with_keypoints((880, 600, 960, 1080), found)])
    (point,) = foot_path(table, "p1", camera=CAM)
    assert (point.x, point.y) == pytest.approx((920.0, 970.0))


def test_ankles_the_calibration_cant_place_leave_the_marker_on_them():
    level = calibration((np.pi / 2, 0.0, 0.0), (0.0, 5.0, 50.0))
    found = {L_ANKLE: (900.0, 100.0), R_ANKLE: (940.0, 100.0)}  # above the horizon
    table = players_table([with_keypoints((880, 20, 960, 110), found)])
    (point,) = foot_path(table, "p1", camera=level)
    assert (point.x, point.y) == pytest.approx((920.0, 100.0))


def seen(t: float, x: float, y: float) -> PlayerRow:
    """A row of p1 whose ankles are straight above the floor point (x, y) in court feet."""
    u, v = pixel(CAM, x, y, ANKLE_HEIGHT_FT)
    found = {L_ANKLE: (u, v), R_ANKLE: (u, v)}
    return with_keypoints((u - 20, v - 100, u + 20, v + 5), found).model_copy(
        update={"t": t, "frame": round(t * 10)}
    )


def hidden(t: float, x: float, y: float) -> PlayerRow:
    """The same with the feet covered: no ankles, and the box ends 40 px above the floor."""
    u, v = pixel(CAM, x, y)
    return row(t, "p1", (u - 20, v - 100, u + 20, v - 40))


def test_feet_hidden_for_a_moment_keep_the_marker_on_the_line_between_the_ankles():
    rows = [seen(1.0, 6.0, 2.0), hidden(1.1, 6.0, 2.0), hidden(1.3, 7.0, 2.0), seen(1.4, 7.0, 2.0)]
    path = foot_path(players_table(rows), "p1", camera=CAM)
    a, b = np.array(pixel(CAM, 6.0, 2.0)), np.array(pixel(CAM, 7.0, 2.0))
    assert [p.t for p in path] == [1.0, 1.1, 1.3, 1.4]
    # By time, not by row: 1.1 s is a quarter of the way and 1.3 s three quarters.
    expected = [a, a + (b - a) / 4, a + (b - a) * 3 / 4, b]
    assert np.array([(p.x, p.y) for p in path]) == pytest.approx(np.array(expected), abs=0.05)


def test_the_gap_is_the_same_when_the_rows_are_out_of_order():
    rows = [seen(1.0, 6.0, 2.0), hidden(1.1, 6.0, 2.0), seen(1.2, 6.0, 2.0)]
    path = foot_path(players_table(rows), "p1", camera=CAM)
    assert foot_path(players_table(rows[::-1]), "p1", camera=CAM) == path


def test_feet_hidden_for_long_put_the_marker_at_the_bottom_of_the_box():
    end = 1.0 + MAX_GAP_S + 0.1
    rows = [seen(1.0, 6.0, 2.0), hidden(1.5, 6.0, 2.0), seen(end, 6.0, 2.0)]
    path = foot_path(players_table(rows), "p1", camera=CAM)
    u, v = pixel(CAM, 6.0, 2.0)
    assert (path[1].x, path[1].y) == pytest.approx((u, v - 40))


def test_ankles_too_far_apart_for_one_player_get_no_line():
    """The id moved to another person, and a line would draw the marker between the two."""
    rows = [
        seen(1.0, 4.0, 40.0),
        hidden(1.2, 4.0, 40.0),
        seen(1.4, 4.0 + MAX_MOVE_FT + 1, 40.0),
    ]
    path = foot_path(players_table(rows), "p1", camera=CAM)
    u, v = pixel(CAM, 4.0, 40.0)
    assert (path[1].x, path[1].y) == pytest.approx((u, v - 40))


def test_a_clip_that_starts_with_hidden_feet_uses_the_ankles_before_it():
    rows = [seen(0.8, 6.0, 2.0), hidden(0.9, 6.0, 2.0), hidden(1.1, 6.0, 2.0), seen(1.2, 6.0, 2.0)]
    tracks = marker_tracks(players_table(rows), reel((1.0, 3.0)), camera=CAM)
    floor = pixel(CAM, 6.0, 2.0)
    assert [t for t, _, _ in tracks["g1_p1_c1"]] == [0.9, 1.1, 1.2]
    for _, x, y in tracks["g1_p1_c1"]:
        assert (x, y) == pytest.approx(floor, abs=0.05)


def test_hidden_feet_with_no_ankles_before_or_after_stay_at_the_bottom_of_the_box():
    rows = [hidden(0.1, 6.0, 2.0), seen(0.2, 6.0, 2.0), hidden(0.3, 6.0, 2.0)]
    path = foot_path(players_table(rows), "p1", camera=CAM)
    u, v = pixel(CAM, 6.0, 2.0)
    assert [p.y for p in path] == pytest.approx([v - 40, v, v - 40], abs=0.05)
    assert [p.x for p in path] == pytest.approx([u, u, u], abs=0.05)


def test_a_point_from_the_hips_inside_a_short_gap_stays_where_it_is():
    hips = {L_SHOULDER: (900.0, 700.0), R_SHOULDER: (940.0, 700.0),
            L_HIP: (900.0, 800.0), R_HIP: (940.0, 800.0)}  # fmt: skip
    cut_off = with_keypoints((880, 600, 960, 1080), hips).model_copy(update={"t": 1.1, "frame": 11})
    rows = [seen(1.0, 10.0, 40.0), cut_off, seen(1.2, 10.0, 40.0)]
    path = foot_path(players_table(rows), "p1", camera=CAM)
    assert (path[1].x, path[1].y) == pytest.approx((920.0, 970.0))
