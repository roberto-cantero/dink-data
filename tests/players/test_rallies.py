"""Rallies from serves: each rally's end and the games of the game log (DESIGN 6.6 step 9, 6.9)."""

import numpy as np
import pyarrow as pa
import pytest

from dinkdata.players.rallies import (
    MAX_RALLY_S,
    ServeCall,
    ball_times,
    build_games,
    rally_end,
    serve_calls,
)

TIMES = np.round(np.arange(0, 600, 0.1), 3)
"""Every frame's t: ten frames a second, so frame i is at i / 10 s here only."""


def call(t: float, server: str, side: str = "right", half: str | None = None, **extra) -> ServeCall:
    team_a_near = server in ("p1", "p2")
    receiver = {"p1": "p3", "p2": "p4", "p3": "p1", "p4": "p2"}[server]
    fields = {
        "t": t,
        "server": server,
        "side": side,
        "half": half or ("near" if team_a_near else "far"),
        "frame": int(np.searchsorted(TIMES, t - 1e-9)),
        "receiver": receiver,
        "conf": 0.8,
        "team_conf": 0.8,
        "formation_start_t": t - 4.0,
    }
    fields.update(extra)
    return ServeCall(**fields)  # type: ignore[arg-type]


def test_without_the_ball_a_rally_ends_where_the_next_formation_starts():
    assert rally_end(10.0, 30.0, None) == 30.0


def test_the_rally_ends_at_the_last_ball_before_a_long_gap():
    ball = np.array([10.2, 10.5, 11.0, 12.4, 13.0, 15.5, 16.0, 29.0])
    assert rally_end(10.0, 30.0, ball, gap=1.5) == 13.0


def test_a_ball_seen_only_after_the_limit_doesnt_count():
    ball = np.array([30.5, 31.0])
    assert rally_end(10.0, 30.0, ball) == 30.0


def test_the_ball_still_flying_at_the_limit_ends_the_rally_at_the_limit():
    """No gap before the limit means the ball may still be in play: too long beats too short."""
    ball = np.arange(10.1, 31.0, 0.5)
    assert rally_end(10.0, 30.0, ball, gap=1.5) == 30.0
    assert rally_end(10.0, 30.0, np.arange(10.1, 29.0, 0.5), gap=1.5) == 30.0


def test_a_ball_gone_for_longer_than_the_gap_before_the_limit_ends_the_rally():
    assert rally_end(10.0, 30.0, np.arange(10.0, 20.01, 0.5), gap=1.5) == pytest.approx(20.0)


def test_three_serves_make_one_game_of_three_rallies():
    calls = [call(20.0, "p1"), call(50.0, "p3"), call(80.0, "p4", "left")]
    (game,) = build_games(calls, TIMES, None, last_t=599.9)
    assert game.id == "g1"
    assert [r.id for r in game.rallies] == ["g1_r1", "g1_r2", "g1_r3"]
    first = game.rallies[0]
    assert (first.start_t, first.end_t) == (20.0, 46.0)
    assert (first.start_frame, first.end_frame) == (200, 460)
    assert first.serve.server == "p1"
    assert first.serve.receiver == "p3"
    assert first.winner_team == "B"
    assert first.winner_source == "next_serve"
    assert first.events == []
    assert first.end_reason is None
    assert not first.reviewed
    assert (game.start_t, game.end_t) == (20.0, game.rallies[-1].end_t)


def test_the_recordings_last_rally_ends_by_the_cap_or_the_last_frame():
    calls = [call(20.0, "p1")]
    (game,) = build_games(calls, TIMES, None, last_t=599.9)
    assert game.rallies[0].end_t == pytest.approx(20.0 + MAX_RALLY_S)
    (game,) = build_games(calls, TIMES, None, last_t=25.0)
    assert game.rallies[0].end_t == 25.0


def test_a_rally_end_never_reaches_the_next_rallys_frame():
    """The next formation starting on the serve's own frame still leaves the rally a frame."""
    calls = [call(20.0, "p1"), call(20.5, "p3", formation_start_t=20.5)]
    (game,) = build_games(calls, TIMES, None, last_t=599.9)
    first, second = game.rallies
    assert first.end_frame < second.start_frame


def test_an_end_switch_makes_a_second_game_with_its_own_ids():
    calls = [call(20.0, "p1"), call(50.0, "p3"), call(400.0, "p1", half="far")]
    calls.append(call(430.0, "p3", half="near"))
    games = build_games(calls, TIMES, None, last_t=599.9)
    assert [g.id for g in games] == ["g1", "g2"]
    assert [r.id for r in games[1].rallies] == ["g2_r1", "g2_r2"]
    assert games[0].rallies[-1].winner_team is None


def test_a_games_last_rally_stops_before_the_break_to_the_next_game():
    calls = [call(20.0, "p1"), call(50.0, "p3"), call(400.0, "p1", half="far")]
    calls.append(call(430.0, "p3", half="near"))
    games = build_games(calls, TIMES, None, last_t=599.9)
    assert games[0].rallies[-1].end_t == pytest.approx(50.0 + MAX_RALLY_S)
    assert games[0].end_t == pytest.approx(50.0 + MAX_RALLY_S)


def test_no_rally_runs_longer_than_the_rally_cap():
    calls = [call(20.0, "p1"), call(150.0, "p3")]
    first = build_games(calls, TIMES, None, last_t=599.9)[0].rallies[0]
    assert first.end_t == pytest.approx(20.0 + MAX_RALLY_S)


def test_a_settled_rallys_confidence_is_its_team_or_winner_confidence_whichever_is_lower():
    calls = [call(20.0, "p1", team_conf=0.95), call(50.0, "p3", team_conf=0.6)]
    first, last = build_games(calls, TIMES, None, last_t=599.9)[0].rallies
    assert first.conf == pytest.approx(0.9)
    assert last.conf == pytest.approx(0.6)


def test_an_unknown_server_keeps_the_rallys_confidence_when_team_and_winner_are_known():
    """Gap A on #187: partner identity never lowers the rally's conf."""
    calls = [call(20.0, "p1", conf=0.2, team_conf=0.95), call(50.0, "p1", side="left")]
    first = build_games(calls, TIMES, None, last_t=599.9)[0].rallies[0]
    assert first.serve.conf == pytest.approx(0.2)
    assert first.winner_team == "A"
    assert first.conf == pytest.approx(0.9)


# Serves from players.parquet ---------------------------------------------------------------

NEAR_RIGHT = [(15.0, 43.0), (5.0, 43.0), (5.0, 1.0), (15.0, 14.0)]
RALLY = [(6.0, 29.0), (14.0, 30.0), (5.0, 15.0), (15.0, 16.0)]


FRAME = (1920, 1080)
CLEAR_BOX = (800.0, 300.0, 860.0, 450.0)
"""A box well inside the frame."""


def players(spans: list[tuple], frame_size: tuple[int, int] = FRAME) -> pa.Table:
    """A players table, ten frames a second: each span gives seconds, feet and player ids, and
    optionally {track index: {"box": ..., "estimated_foot": ...}} for some people."""
    from dinkdata.contracts.players import KEYPOINTS, PlayerRow, players_table

    rows, t = [], 0.0
    for seconds, feet, ids, *extra in spans:
        changes = extra[0] if extra else {}
        for _ in range(round(seconds * 10)):
            for track, (foot, player) in enumerate(zip(feet, ids, strict=True), start=1):
                fields = {"box": CLEAR_BOX, "estimated_foot": False} | changes.get(track - 1, {})
                rows.append(
                    PlayerRow(
                        frame=round(t * 10),
                        t=round(t, 3),
                        player_id=player,
                        track_id=track,
                        team=None if player is None else ("A" if player in ("p1", "p2") else "B"),
                        keypoints=[(0.0, 0.0, 0.0)] * KEYPOINTS,
                        foot_court=foot,
                        conf=0.9,
                        foot_conf=0.9,
                        **fields,
                    )
                )
            t += 0.1
    return players_table(rows)


def test_serve_calls_name_the_server_and_receiver_from_the_tracks_ids():
    table = players(
        [(3.0, NEAR_RIGHT, ["p1", "p2", "p3", "p4"]), (5.0, RALLY, ["p1", "p2", "p3", "p4"])]
    )
    (serve,) = serve_calls(table, frame_size=FRAME)
    assert (serve.server, serve.receiver, serve.side, serve.half) == ("p1", "p3", "right", "near")
    assert serve.formation_start_t == 0.0
    assert serve.conf == pytest.approx(1.0)


def test_a_serve_whose_serving_team_has_no_id_is_left_out():
    table = players([(3.0, NEAR_RIGHT, [None, None, "p3", "p4"]), (5.0, RALLY, [None] * 4)])
    assert serve_calls(table, frame_size=FRAME) == []


def test_a_server_with_no_id_is_unknown_and_named_from_the_partner():
    table = players([(3.0, NEAR_RIGHT, [None, "p2", "p3", "p4"]), (5.0, RALLY, [None] * 4)])
    (serve,) = serve_calls(table, frame_size=FRAME)
    assert serve.server == "p1"
    assert serve.conf < 0.5
    assert serve.team_conf == pytest.approx(1.0)


def test_a_clearly_seen_server_is_known():
    table = players([(3.0, NEAR_RIGHT, ["p1", "p2", "p3", "p4"]), (5.0, RALLY, [None] * 4)])
    (serve,) = serve_calls(table, frame_size=FRAME)
    assert serve.conf >= 0.5


@pytest.mark.parametrize(
    "box",
    [
        (800.0, 900.0, 860.0, 1080.0),
        (0.0, 300.0, 60.0, 450.0),
        (1870.0, 300.0, 1920.0, 450.0),
        (800.0, 0.0, 860.0, 150.0),
    ],
)
def test_a_server_whose_box_touches_the_frame_edge_is_unknown(box):
    cut = {0: {"box": box}}
    table = players([(3.0, NEAR_RIGHT, ["p1", "p2", "p3", "p4"], cut), (5.0, RALLY, [None] * 4)])
    (serve,) = serve_calls(table, frame_size=FRAME)
    assert serve.server == "p1"
    assert serve.conf < 0.5
    assert serve.team_conf == pytest.approx(1.0)


def test_a_server_whose_foot_comes_from_the_hips_is_unknown():
    hips = {0: {"estimated_foot": True}}
    table = players([(3.0, NEAR_RIGHT, ["p1", "p2", "p3", "p4"], hips), (5.0, RALLY, [None] * 4)])
    (serve,) = serve_calls(table, frame_size=FRAME)
    assert serve.conf < 0.5


def test_a_server_cut_off_in_only_a_few_formation_frames_stays_known():
    cut = {0: {"box": (800.0, 900.0, 860.0, 1080.0)}}
    table = players(
        [
            (2.5, NEAR_RIGHT, ["p1", "p2", "p3", "p4"]),
            (0.5, NEAR_RIGHT, ["p1", "p2", "p3", "p4"], cut),
        ]
        + [(5.0, RALLY, [None] * 4)]
    )
    (serve,) = serve_calls(table, frame_size=FRAME)
    assert serve.conf >= 0.5


def test_a_cut_off_partner_doesnt_make_the_server_unknown():
    cut = {1: {"box": (800.0, 900.0, 860.0, 1080.0), "estimated_foot": True}}
    table = players([(3.0, NEAR_RIGHT, ["p1", "p2", "p3", "p4"], cut), (5.0, RALLY, [None] * 4)])
    (serve,) = serve_calls(table, frame_size=FRAME)
    assert serve.conf >= 0.5


def test_ids_that_disagree_across_the_formation_lower_the_confidence():
    table = players(
        [(1.5, NEAR_RIGHT, ["p1", "p2", "p3", "p4"]), (0.5, NEAR_RIGHT, ["p2", "p1", "p3", "p4"])]
        + [(5.0, RALLY, ["p1", "p2", "p3", "p4"])]
    )
    (serve,) = serve_calls(table, frame_size=FRAME)
    assert serve.server == "p1"
    assert serve.conf == pytest.approx(0.75)
    assert serve.team_conf == pytest.approx(1.0)


def test_a_receiver_named_on_the_servers_team_is_unknown():
    table = players([(3.0, NEAR_RIGHT, ["p1", "p2", "p2", "p4"]), (5.0, RALLY, [None] * 4)])
    (serve,) = serve_calls(table, frame_size=FRAME)
    assert serve.receiver is None


def test_only_confident_detected_ball_rows_count_for_the_rally_end():
    """Interpolated rows, hidden rows and low-confidence rows (paddles, people) are left out."""
    from dinkdata.contracts.ball import BALL, BallRow

    def ball(t, visible=True, conf=0.9, interpolated=False):
        xy = (5.0, 5.0) if visible else (None, None)
        return BallRow(frame=round(t * 10), t=t, x=xy[0], y=xy[1], visible=visible, conf=conf,
                       interpolated=interpolated, peaks=[])  # fmt: skip

    table = BALL.table(
        [
            ball(1.0),
            ball(1.1, interpolated=True),
            ball(1.2, visible=False, conf=0.8),
            ball(1.3, conf=0.2),
            ball(1.4),
        ]  # fmt: skip
    )
    assert list(ball_times(table, conf_floor=0.5)) == [1.0, 1.4]


def test_a_server_below_the_colour_margin_is_unknown_and_keeps_the_team():
    from dinkdata.players.rallies import mark_colour_unknown

    calls = [call(20.0, "p1", conf=0.9), call(50.0, "p1", conf=0.9), call(80.0, "p2", conf=0.9)]
    marked = mark_colour_unknown(calls, [float("inf"), 0.01, 0.3], min_margin=0.05)
    assert [c.conf for c in marked] == [0.9, pytest.approx(0.25), 0.9]
    assert [c.team_conf for c in marked] == [0.8, 0.8, 0.8]
    assert [c.server for c in marked] == ["p1", "p1", "p2"]


def test_serve_calls_keep_each_formation_frames_rows():
    table = players([(3.0, NEAR_RIGHT, ["p1", "p2", "p3", "p4"]), (5.0, RALLY, [None] * 4)])
    (serve,) = serve_calls(table, frame_size=FRAME)
    ids = table.column("player_id").to_pylist()
    assert serve.formation_rows
    assert all([ids[r] for r in rows] == ["p1", "p2", "p3", "p4"] for rows in serve.formation_rows)
