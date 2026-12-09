"""The reel marker's path and the title card's photo, from players.parquet (DESIGN 3.3)."""

import pytest

from dinkdata.contracts.highlights import Clip, Reel
from dinkdata.contracts.players import KEYPOINTS, PlayerRow, players_table
from dinkdata.highlights.markers import best_sightings, marker_tracks


def row(t: float, player: str | None, box: tuple[float, float, float, float], track: int = 1,
        conf: float = 0.9) -> PlayerRow:  # fmt: skip
    """A row whose keypoints are all missing, so the foot point is the box's bottom centre."""
    return PlayerRow(
        frame=round(t * 10),
        t=t,
        player_id=player,  # type: ignore[arg-type]
        track_id=track,
        team=None if player is None else ("A" if player in ("p1", "p2") else "B"),
        box=box,
        keypoints=[(0.0, 0.0, 0.0)] * KEYPOINTS,
        foot_court=(1.0, 1.0),
        estimated_foot=False,
        conf=conf,
        foot_conf=0.9,
    )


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


def test_the_best_sighting_is_the_most_confident_tallest_box_away_from_the_frame_edges():
    table = players_table(
        [
            row(0.1, "p1", (10, 10, 30, 50), conf=0.9),
            row(0.2, "p1", (10, 10, 30, 90), conf=0.9),
            row(0.3, "p1", (0, 10, 30, 190), conf=0.99),
            row(0.4, "p3", (50, 10, 70, 40), track=3),
            row(0.4, None, (80, 10, 99, 100), track=4),
        ]
    )
    best = best_sightings(table, frame_size=(200, 200))
    assert set(best) == {"p1", "p3"}
    assert best["p1"].frame == 2
    assert best["p1"].box == pytest.approx((10, 10, 30, 90))
