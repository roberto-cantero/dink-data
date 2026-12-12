"""The reel marker's path from players.parquet (DESIGN 3.3)."""

from dinkdata.contracts.highlights import Clip, Reel
from dinkdata.contracts.players import players_table
from dinkdata.highlights.markers import foot_path, marker_at, marker_tracks
from tests.fixtures.player_rows import row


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
    tracks = marker_tracks(table, reel((0.8, 3.0)), frame_height=200)
    assert tracks == {"g1_p1_c1": [(0.5, 20.0, 50.0), (1.0, 30.0, 60.0), (2.5, 60.0, 60.0)]}


def test_a_clip_where_the_player_is_never_seen_gets_no_marker():
    table = players_table([row(0.5, "p2", (10, 10, 30, 50))])
    assert marker_tracks(table, reel((0.0, 3.0)), frame_height=200) == {}


def test_a_row_before_the_clip_with_no_foot_point_leaves_the_marker_on_the_last_one():
    # The 0.7 s box touches the bottom edge and has no hips, so it has no foot point.
    table = players_table([row(0.5, "p1", (10, 10, 30, 50)), row(0.7, "p1", (10, 100, 30, 200))])
    tracks = marker_tracks(table, reel((0.8, 3.0)), frame_height=200)
    assert tracks == {"g1_p1_c1": [(0.5, 20.0, 50.0)]}


def test_the_marker_on_a_frame_is_the_last_foot_point_at_or_before_it():
    table = players_table(
        [
            row(0.5, "p1", (10, 10, 30, 50)),
            row(1.0, "p1", (20, 10, 40, 60)),
            row(1.0, "p2", (100, 10, 120, 60), track=2),
        ]
    )
    path = foot_path(table, "p1", frame_height=200)
    assert [(p.frame, p.x, p.y) for p in path] == [(5, 20.0, 50.0), (10, 30.0, 60.0)]
    assert marker_at(path, 4) is None
    assert marker_at(path, 5) == path[0]
    assert marker_at(path, 9) == path[0]
    assert marker_at(path, 400) == path[1]
