"""Rallies from serves: each rally's end and the games of the game log (DESIGN 6.6 step 9, 6.9)."""

from dataclasses import replace

import numpy as np
import pyarrow as pa
import pytest

from dinkdata.players.flights import Flight
from dinkdata.players.game_mode import label_runs
from dinkdata.players.rallies import (
    DOUBT_CONF,
    DOUBT_GAP_S,
    MAX_RALLY_S,
    NO_BALL_S,
    REST_LAG_S,
    REST_REACH,
    REST_S,
    ServeCall,
    ball_at_rest,
    build_games,
    mark_no_ball,
    rally_end,
    serve_calls,
)
from dinkdata.players.serve_time import AWAY_BOXES, HIT_LEAD_S, NEAR_BOXES, BallSeen
from dinkdata.serves.sequence import RULES_CONF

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
    """Gap A on #187: partner identity never lowers the rally's conf. The other team serves
    next, so the rally is settled whichever partner served."""
    calls = [call(20.0, "p1", conf=0.2, team_conf=0.95), call(50.0, "p3")]
    first = build_games(calls, TIMES, None, last_t=599.9)[0].rallies[0]
    assert first.serve.conf == pytest.approx(0.2)
    assert first.winner_team == "B"
    assert first.conf == pytest.approx(0.9)


def test_an_unknown_server_before_the_same_team_serves_again_leaves_the_rally_unsettled():
    """Gap B on #187: the serves can't show whether p1 or the partner served next, so the rally
    takes the rules' confidence, though the team is known."""
    calls = [call(20.0, "p1", conf=0.2, team_conf=0.95), call(50.0, "p1", side="left")]
    first = build_games(calls, TIMES, None, last_t=599.9)[0].rallies[0]
    assert first.winner_team == "A"
    assert first.conf == pytest.approx(RULES_CONF)


# Serves from players.parquet ---------------------------------------------------------------

NEAR_RIGHT = [(15.0, 43.0), (5.0, 43.0), (5.0, -1.0), (15.0, 14.0)]
FAR_LEFT = [(15.0, 1.0), (5.0, 1.0), (5.0, 45.0), (15.0, 30.0)]
RALLY = [(6.0, 29.0), (14.0, 30.0), (5.0, 15.0), (15.0, 16.0)]


def players(spans: list[tuple]) -> pa.Table:
    """A players table, ten frames a second: each span gives seconds, feet and player ids, and
    optionally {track index: {"box": ..., "estimated_foot": ...}} for some people."""
    from dinkdata.contracts.players import KEYPOINTS, PlayerRow, players_table

    rows, t = [], 0.0
    for seconds, feet, ids, *extra in spans:
        changes = extra[0] if extra else {}
        for _ in range(round(seconds * 10)):
            for track, (foot, player) in enumerate(zip(feet, ids, strict=True), start=1):
                fields = {"box": (0.0, 0.0, 10.0, 20.0), "estimated_foot": False} | changes.get(
                    track - 1, {}
                )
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


def ball_leaving_at(start_t: float) -> BallSeen:
    """A ball that flies away from every person's box, 20 px tall, from `start_t` on."""
    step = 20.0 * (NEAR_BOXES + AWAY_BOXES)
    clock = np.round(np.arange(0.0, 8.0, 0.1), 3)
    t = np.round(start_t + np.arange(6) / 10, 3)
    return BallSeen(
        frame=np.array([round(x * 10) for x in t]),
        t=t,
        x=np.full(6, 5.0),
        y=10.0 - step * np.arange(6),
        clock_frame=np.arange(len(clock)),
        clock_t=clock,
    )


def test_serve_calls_name_the_server_and_receiver_from_the_tracks_ids():
    table = players(
        [(3.0, NEAR_RIGHT, ["p1", "p2", "p3", "p4"]), (5.0, RALLY, ["p1", "p2", "p3", "p4"])]
    )
    (serve,) = serve_calls(table)
    assert (serve.server, serve.receiver, serve.side, serve.half) == ("p1", "p3", "right", "near")
    assert serve.formation_start_t == 0.0
    assert serve.conf == pytest.approx(1.0)


def test_a_serve_whose_serving_team_has_no_id_is_left_out():
    table = players([(3.0, NEAR_RIGHT, [None, None, "p3", "p4"]), (5.0, RALLY, [None] * 4)])
    assert serve_calls(table) == []


def test_a_server_with_no_id_is_unknown_and_named_from_the_partner():
    table = players([(3.0, NEAR_RIGHT, [None, "p2", "p3", "p4"]), (5.0, RALLY, [None] * 4)])
    (serve,) = serve_calls(table)
    assert serve.server == "p1"
    assert serve.conf < 0.5
    assert serve.team_conf == pytest.approx(1.0)


def test_a_clearly_seen_server_is_known():
    table = players([(3.0, NEAR_RIGHT, ["p1", "p2", "p3", "p4"]), (5.0, RALLY, [None] * 4)])
    (serve,) = serve_calls(table)
    assert serve.conf >= 0.5


def test_a_cut_off_server_stays_known():
    """The edge and hips rules of spec decision 4 were dropped after the dev measurement (#189)."""
    cut = {0: {"box": (800.0, 900.0, 860.0, 1080.0), "estimated_foot": True}}
    table = players([(3.0, NEAR_RIGHT, ["p1", "p2", "p3", "p4"], cut), (5.0, RALLY, [None] * 4)])
    (serve,) = serve_calls(table)
    assert serve.conf >= 0.5


def test_ids_that_disagree_across_the_formation_lower_the_confidence():
    table = players(
        [(1.5, NEAR_RIGHT, ["p1", "p2", "p3", "p4"]), (0.5, NEAR_RIGHT, ["p2", "p1", "p3", "p4"])]
        + [(5.0, RALLY, ["p1", "p2", "p3", "p4"])]
    )
    (serve,) = serve_calls(table)
    assert serve.server == "p1"
    assert serve.conf == pytest.approx(0.75)
    assert serve.team_conf == pytest.approx(1.0)


def test_a_receiver_named_on_the_servers_team_is_unknown():
    table = players([(3.0, NEAR_RIGHT, ["p1", "p2", "p2", "p4"]), (5.0, RALLY, [None] * 4)])
    (serve,) = serve_calls(table)
    assert serve.receiver is None


def test_a_ball_track_times_the_serve_at_the_hit():
    table = players(
        [(3.0, NEAR_RIGHT, ["p1", "p2", "p3", "p4"]), (5.0, RALLY, ["p1", "p2", "p3", "p4"])]
    )
    ball = ball_leaving_at(1.5)
    clock = ball.clock_t
    (without,) = serve_calls(table)
    (serve,) = serve_calls(table, ball)
    assert without.timed_by == "formation"
    lead = round(HIT_LEAD_S * 10)
    assert (serve.frame, serve.timed_by) == (15 - lead, "ball")
    assert serve.t == pytest.approx(clock[15 - lead])
    assert serve.formation_start_t == without.formation_start_t


def test_a_server_below_the_colour_margin_is_unknown_and_keeps_the_team():
    from dinkdata.players.rallies import mark_colour_unknown

    calls = [call(20.0, "p1", conf=0.9), call(50.0, "p1", conf=0.9), call(80.0, "p2", conf=0.9)]
    marked = mark_colour_unknown(calls, [float("inf"), 0.01, 0.3], min_margin=0.05)
    assert [c.conf for c in marked] == [0.9, pytest.approx(0.25), 0.9]
    assert [c.team_conf for c in marked] == [0.8, 0.8, 0.8]
    assert [c.server for c in marked] == ["p1", "p1", "p2"]


def test_a_colour_margin_that_isnt_a_number_is_unknown():
    from dinkdata.players.rallies import mark_colour_unknown

    (marked,) = mark_colour_unknown([call(20.0, "p1", conf=0.9)], [float("nan")])
    assert marked.conf < 0.5


def test_serve_calls_keep_each_formation_frames_rows():
    table = players([(3.0, NEAR_RIGHT, ["p1", "p2", "p3", "p4"]), (5.0, RALLY, [None] * 4)])
    (serve,) = serve_calls(table)
    ids = table.column("player_id").to_pylist()
    assert serve.formation_rows
    assert all([ids[r] for r in rows] == ["p1", "p2", "p3", "p4"] for rows in serve.formation_rows)


def test_a_serve_with_the_receiver_out_of_view_has_no_receiver():
    cut = [NEAR_RIGHT[0], NEAR_RIGHT[1], NEAR_RIGHT[3]]
    table = players([(3.0, cut, ["p1", "p2", "p4"]), (5.0, RALLY, [None] * 4)])
    (serve,) = serve_calls(table)
    assert (serve.server, serve.side, serve.receiver) == ("p1", "right", None)
    assert serve.server_known
    assert all(rows[2] is None and rows[3] is not None for rows in serve.formation_rows)


def test_quick_serve_practice_from_changing_ends_is_a_drill():
    """People line up for a serve every 5 s, the near team and then the far team. The detector
    keeps only serves 7 s apart, and game mode still sees the pace of them all."""
    ids = ["p1", "p2", "p3", "p4"]
    ends = [(NEAR_RIGHT, ids), (FAR_LEFT, ["p3", "p4", "p1", "p2"])]
    spans = [s for i in range(41) for s in ((2.0, *ends[i % 2]), (3.0, RALLY, ids))]
    (run,) = label_runs(serve_calls(players(spans)))
    assert run.type == "drill"


def test_a_games_last_rally_stops_where_the_next_games_first_formation_starts():
    """Seen on a real recording: two serves on the other end start a new game 40 s after the
    first game's last serve, sooner than a rally's cap of 60 s."""
    calls = [
        call(20.0, "p1"),
        call(50.0, "p3"),
        call(90.0, "p3", half="near"),
        call(120.0, "p1", half="far"),
    ]
    first, second = build_games(calls, TIMES, None, last_t=599.9)
    assert first.end_t == 86.0
    assert first.end_frame < second.start_frame
    assert first.rallies[-1].winner_team is None


# One near serving player out of view (#239) ------------------------------------------------

SERVER_ONLY = [NEAR_RIGHT[0], *NEAR_RIGHT[2:]]
PARTNER_ONLY = NEAR_RIGHT[1:]


def test_a_server_out_of_view_is_unknown_and_named_from_the_partner():
    table = players([(3.0, PARTNER_ONLY, ["p2", "p3", "p4"]), (5.0, RALLY, [None] * 4)])
    (serve,) = serve_calls(table)
    assert (serve.server, serve.receiver, serve.side, serve.half) == ("p1", "p3", "right", "near")
    assert not serve.server_known
    assert serve.team_conf == pytest.approx(1.0)
    assert all(rows[0] is None and rows[1] is not None for rows in serve.formation_rows)


def test_a_server_whose_partner_is_out_of_view_is_known():
    table = players([(3.0, SERVER_ONLY, ["p1", "p3", "p4"]), (5.0, RALLY, [None] * 4)])
    (serve,) = serve_calls(table)
    assert (serve.server, serve.receiver) == ("p1", "p3")
    assert serve.server_known
    assert serve.team_conf == pytest.approx(1.0)
    assert all(rows[0] is not None and rows[1] is None for rows in serve.formation_rows)


def test_a_server_in_view_for_part_of_the_formation_keeps_the_team_sure():
    """The server is seen for 1 s of 4. Their partner shows the team in the other frames, so
    only the server's identity is unsure."""
    table = players(
        [(1.0, NEAR_RIGHT, ["p1", "p2", "p3", "p4"]), (3.0, PARTNER_ONLY, ["p2", "p3", "p4"])]
        + [(5.0, RALLY, [None] * 4)]
    )
    (serve,) = serve_calls(table)
    assert serve.server == "p1"
    assert serve.conf == pytest.approx(0.25)
    assert serve.team_conf == pytest.approx(1.0)


def test_a_lone_partner_never_becomes_a_known_server():
    """The server is seen for 1 s, just right of the centre line. Their partner is then alone,
    still left of it, but nearer to the server's place than to their own."""
    far = NEAR_RIGHT[2:]
    table = players(
        [(1.0, [(11.0, 43.0), (5.0, 43.0), *far], ["p1", "p2", "p3", "p4"])]
        + [(2.0, [(8.5, 43.0), *far], ["p2", "p3", "p4"]), (5.0, RALLY, [None] * 4)]
    )
    (serve,) = serve_calls(table)
    assert serve.server == "p1"
    assert not serve.server_known


def test_one_frame_with_a_stranger_doesnt_make_a_lone_partner_the_server():
    """For one frame someone else stands left of the partner, which makes the partner the one on
    the serving side."""
    far = NEAR_RIGHT[2:]
    alone = (1.5, PARTNER_ONLY, ["p2", "p3", "p4"])
    stranger = (0.1, [(1.0, 43.0), (5.0, 43.0), *far], [None, "p2", "p3", "p4"])
    table = players([alone, stranger, alone, (5.0, RALLY, [None] * 4)])
    (serve,) = serve_calls(table)
    assert not serve.server_known
    assert serve.team_conf == pytest.approx(1.0)


def test_a_lone_partner_with_no_id_leaves_the_serve_out():
    table = players([(3.0, PARTNER_ONLY, [None, "p3", "p4"]), (5.0, RALLY, [None] * 4)])
    assert serve_calls(table) == []


def test_a_server_out_of_view_keeps_the_formations_time():
    """The ball leaves the partner's box here, but the partner didn't serve, so there is no
    flight to time the serve by."""
    ball = ball_leaving_at(1.5)
    ids = ["p1", "p2", "p3", "p4"]
    (seen,) = serve_calls(
        players([(3.0, SERVER_ONLY, ["p1", "p3", "p4"]), (5.0, RALLY, ids)]), ball
    )
    (unseen,) = serve_calls(
        players([(3.0, PARTNER_ONLY, ["p2", "p3", "p4"]), (5.0, RALLY, ids)]), ball
    )
    assert (seen.timed_by, unseen.timed_by) == ("ball", "formation")


def test_serves_with_one_serving_player_seen_still_make_a_game():
    """Every near serve shows only the server's partner, so half the servers are unknown."""
    ids = ["p1", "p2", "p3", "p4"]
    ends = [(PARTNER_ONLY, ["p2", "p3", "p4"]), (FAR_LEFT, ["p3", "p4", "p1", "p2"])]
    spans = [s for i in range(10) for s in ((3.0, *ends[i % 2]), (15.0, RALLY, ids))]
    calls = serve_calls(players(spans))
    assert [c.server_known for c in calls] == [False, True] * 5
    (run,) = label_runs(calls)
    assert run.type == "game"
    (game,) = build_games(calls, TIMES, None, last_t=180.0)
    assert [r.serve.server for r in game.rallies] == ["p1", "p3"] * 5
    assert [r.winner_team for r in game.rallies] == ["B", "A"] * 4 + ["B", None]
    assert all(r.conf == pytest.approx(0.9) for r in game.rallies[:-1])


def test_a_games_last_rally_stops_at_a_next_game_that_opens_with_the_server_out_of_view():
    """The teams switch ends, and team B's partner is alone in view at the next two serves."""
    ids = ["p1", "p2", "p3", "p4"]
    switched = ["p4", "p1", "p2"]
    table = players(
        [(3.0, NEAR_RIGHT, ids), (15.0, RALLY, ids), (3.0, FAR_LEFT, ["p3", "p4", "p1", "p2"])]
        + [(15.0, RALLY, ids), (3.0, PARTNER_ONLY, switched), (15.0, RALLY, ids)]
        + [(3.0, PARTNER_ONLY, switched), (15.0, RALLY, ids)]
    )
    first, second = build_games(serve_calls(table), TIMES, None, last_t=72.0)
    assert [len(g.rallies) for g in (first, second)] == [2, 2]
    assert first.end_frame < second.start_frame
    assert {r.serve.server for r in second.rallies} == {"p3"}


def ball_at(*spans: tuple[float, float]) -> BallSeen:
    """A ball seen in every frame of each span, on the clock of TIMES."""
    t = np.concatenate([TIMES[(a <= TIMES) & (b >= TIMES)] for a, b in spans])
    frame = np.searchsorted(TIMES, t - 1e-9)
    return BallSeen(
        frame=frame,
        t=t,
        x=np.zeros(len(t)),
        y=np.zeros(len(t)),
        clock_frame=np.arange(len(TIMES)),
        clock_t=TIMES,
    )


def played(calls: list[ServeCall], ball: BallSeen | None) -> list[list[float]]:
    """The serve times of each game's rallies, after the no-ball rule."""
    games = build_games(mark_no_ball(calls, ball), TIMES, ball and ball.t, last_t=599.9)
    return [[r.start_t for r in g.rallies] for g in games]


def test_a_serve_with_no_ball_after_it_is_dropped():
    calls = [call(10.0, "p1"), call(30.0, "p1", "left"), call(50.0, "p3")]
    assert played(calls, ball_at((10, 18), (50, 58))) == [[10.0, 50.0]]


def test_a_serve_whose_ball_shows_up_late_is_kept():
    """The tracker often misses the ball at the hit, so one sighting inside the window is enough."""
    late = 30.0 + NO_BALL_S
    calls = [call(10.0, "p1"), call(30.0, "p1", "left")]
    assert played(calls, ball_at((10, 18), (late, late))) == [[10.0, 30.0]]
    assert played(calls, ball_at((10, 18), (late + 0.1, late + 5))) == [[10.0]]


def test_a_ball_seen_only_before_the_serve_doesnt_keep_it():
    calls = [call(10.0, "p1"), call(30.0, "p1", "left")]
    assert played(calls, ball_at((10, 18), (25, 30))) == [[10.0]]


def test_without_a_ball_track_no_serve_is_dropped():
    calls = [call(10.0, "p1"), call(30.0, "p1", "left")]
    assert mark_no_ball(calls, None) == calls
    assert played(calls, None) == [[10.0, 30.0]]


def test_a_game_with_no_ball_after_any_serve_keeps_them_all():
    """A tracker that lost a whole game says nothing about its serves, so the game stays."""
    first = [call(10.0, "p1"), call(30.0, "p1", "left")]
    second = [call(300.0, "p1"), call(320.0, "p1", "left")]
    assert played([*first, *second], ball_at((10, 18))) == [[10.0], [300.0, 320.0]]


def test_a_serve_too_near_the_end_of_the_recording_to_judge_is_kept():
    late = float(TIMES[-1]) - NO_BALL_S + 0.2
    near_end = call(late, "p1", "left")
    assert not mark_no_ball([near_end], ball_at((10, 18)))[0].no_ball
    assert mark_no_ball([call(late - 1.0, "p1")], ball_at((10, 18)))[0].no_ball


def test_dropped_serves_dont_split_a_game():
    """200 s lie between the serves that stay, more than the break between games. The players were
    lining up in between, so it is one game."""
    calls = [call(10.0, "p1"), call(110.0, "p1", "left"), call(210.0, "p3")]
    assert played(calls, ball_at((10, 18), (210, 218))) == [[10.0, 210.0]]


def test_the_rally_before_dropped_serves_keeps_its_end():
    """The players were already back in a formation, so the ball seen until then was dead."""
    calls = [call(10.0, "p1"), call(30.0, "p1", "left"), call(40.0, "p2"), call(60.0, "p3")]
    ball = ball_at((10, 27), (44, 47), (60, 68))
    before = build_games(calls, TIMES, ball.t, last_t=599.9)[0].rallies[0]
    game = build_games(mark_no_ball(calls, ball), TIMES, ball.t, last_t=599.9)[0]
    assert [r.start_t for r in game.rallies] == [10.0, 60.0]
    assert [r.id for r in game.rallies] == ["g1_r1", "g1_r2"]
    after = game.rallies[0]
    assert after.end_t == before.end_t == 26.0  # the first dropped formation starts at 26 s


def test_the_rally_before_a_dropped_serve_keeps_its_end_to_the_frame():
    """The dropped serve can be on its formation's first frame, which the rally never reaches."""
    calls = [call(10.0, "p1"), call(30.0, "p1", "left", formation_start_t=30.0), call(50.0, "p3")]
    ball = ball_at((10, 30), (50, 58))
    before = build_games(calls, TIMES, ball.t, last_t=599.9)[0].rallies[0]
    after = build_games(mark_no_ball(calls, ball), TIMES, ball.t, last_t=599.9)[0].rallies[0]
    assert (after.end_t, after.end_frame) == (before.end_t, before.end_frame)


def test_a_dropped_first_serve_of_a_game_still_ends_the_last_rally_before_it():
    calls = [call(10.0, "p1"), call(200.0, "p3"), call(220.0, "p3", "left")]
    ball = ball_at((10, 199), (220, 228))
    before = build_games(calls, TIMES, ball.t, last_t=599.9)[0].rallies[-1]
    games = build_games(mark_no_ball(calls, ball), TIMES, ball.t, last_t=599.9)
    assert [[r.start_t for r in g.rallies] for g in games] == [[10.0], [220.0]]
    assert games[0].rallies[-1].end_t == before.end_t


def test_a_dropped_serve_no_longer_decides_the_winner_before_it():
    """The false serve said p3's team served next. The real next serve is p1's again."""
    calls = [call(10.0, "p1"), call(30.0, "p3"), call(50.0, "p1", "left")]
    ball = ball_at((10, 18), (50, 58))
    assert build_games(calls, TIMES, ball.t, last_t=599.9)[0].rallies[0].winner_team == "B"
    marked = mark_no_ball(calls, ball)
    assert build_games(marked, TIMES, ball.t, last_t=599.9)[0].rallies[0].winner_team == "A"


def trips(*starts: float) -> list[Flight]:
    """The ball going over the net from the back of the court at these times."""
    return [Flight(start_t=t, cross_t=t + 0.5, half="near", x=15.0) for t in starts]


def first_rally(next_t: float, flights: list[Flight] | None):
    """The rally served at 10 s, whose ball is last seen at 18 s, with a next serve at `next_t`."""
    calls = [call(10.0, "p1"), call(next_t, "p3")]
    ball = ball_at((10, 18), (next_t, next_t + 8)).t
    return build_games(calls, TIMES, ball, last_t=599.9, flights=flights)[0].rallies[0]


def test_play_in_a_long_gap_makes_the_winner_doubtful_and_keeps_it():
    """Two trips over the net after the rally ended: the run missed a serve there."""
    doubtful = first_rally(50.0, trips(25.0, 27.0))
    assert doubtful.end_t == pytest.approx(18.0)
    assert doubtful.winner_team == "B"
    assert doubtful.winner_source == "next_serve"
    assert doubtful.conf == pytest.approx(DOUBT_CONF)
    assert DOUBT_CONF < 0.5


def test_a_long_gap_without_play_keeps_the_winners_confidence():
    """One ball over the net is often someone passing it to the server."""
    sure = first_rally(50.0, [])
    assert first_rally(50.0, trips(25.0)) == sure
    assert first_rally(50.0, None) == sure
    assert sure.conf > 0.5


def test_play_in_a_short_gap_keeps_the_winners_confidence():
    next_t = 18.0 + DOUBT_GAP_S - 1
    assert first_rally(next_t, trips(20.0, 22.0)).conf > 0.5


def test_the_rallys_own_flights_and_the_next_serves_dont_make_it_doubtful():
    assert first_rally(50.0, trips(11.0, 13.0, 15.0, 47.0, 50.0)).conf > 0.5


def test_a_rally_with_no_winner_isnt_marked():
    calls = [call(10.0, "p1", team_conf=0.8)]
    ball = ball_at((10, 18)).t
    (game,) = build_games(calls, TIMES, ball, last_t=599.9, flights=trips(25.0, 27.0))
    assert game.rallies[0].winner_team is None
    assert game.rallies[0].conf == pytest.approx(0.8)


HEIGHT = 1000
"""The picture's height in pixels for the rest rule."""


def moving(*spans: tuple[float, float, float]) -> BallSeen:
    """A ball seen in every frame of each (start, end, reach) span. Every second it goes down over
    `reach` picture heights and jumps back to the top."""
    parts = [(TIMES[(a <= TIMES) & (b >= TIMES)], reach) for a, b, reach in spans]
    t = np.concatenate([times for times, _ in parts])
    y = np.concatenate([(times % 1.0) * reach * HEIGHT / 0.9 for times, reach in parts])
    return BallSeen(
        frame=np.searchsorted(TIMES, t - 1e-9),
        t=t,
        x=np.zeros(len(t)),
        y=y,
        clock_frame=np.arange(len(TIMES)),
        clock_t=TIMES,
    )


def rests_early(ball: BallSeen, height: int = HEIGHT) -> bool:
    """Whether the ball is at rest while a whole `REST_S` of sightings follows. The last sightings
    of a track have little after them, so they always count as rest."""
    return bool(np.any(ball_at_rest(ball, height) < ball.t[-1] - REST_S))


def test_a_ball_that_stops_is_at_rest_from_its_first_sighting_there():
    ball = moving((10, 20, 0.5), (20.1, 30, REST_REACH / 2))
    rest = ball_at_rest(ball, HEIGHT)
    # at 20.0 the ball is back at the top, which is where it then stays
    assert rest[0] == pytest.approx(20.0)
    assert rest[-1] == pytest.approx(30.0)


def test_a_ball_that_moves_farther_than_the_reach_isnt_at_rest():
    assert not rests_early(moving((10, 30, REST_REACH * 1.5)))


def test_a_short_stop_isnt_rest():
    """A player who catches a slow ball on the paddle holds it for less than `REST_S`."""
    ball = moving((10, 20, 0.5), (20.1, 20 + REST_S - 0.3, 0.01), (20 + REST_S - 0.2, 30, 0.5))
    assert not rests_early(ball)


def test_rest_scales_with_the_picture():
    ball = moving((10, 30, REST_REACH * 1.5))
    assert ball_at_rest(ball, HEIGHT * 2)[0] == pytest.approx(10.0)


def test_sideways_moves_count_as_much_as_up_and_down():
    up = moving((10, 30, 0.5))
    sideways = replace(up, x=up.y, y=up.x)
    assert not rests_early(sideways)


def test_the_rally_ends_just_after_the_ball_comes_to_rest():
    ball_t = np.arange(10.1, 30.0, 0.1)
    rest = np.array([20.0, 20.1, 25.0])
    assert rally_end(10.0, 30.0, ball_t, rest) == pytest.approx(20.0 + REST_LAG_S)


def test_a_ball_at_rest_before_the_serve_or_after_the_limit_doesnt_count():
    ball_t = np.arange(10.1, 30.0, 0.1)
    assert rally_end(10.0, 30.0, ball_t, np.array([9.0, 10.0, 30.5])) == 30.0


def test_rest_never_makes_a_rally_longer():
    ball_t = np.array([10.2, 11.0, 12.0, 13.0, 20.0])
    assert rally_end(10.0, 30.0, ball_t, np.array([13.0])) == 13.0  # the gap ends it first
    near_limit = np.arange(10.1, 30.1, 0.1)
    assert rally_end(10.0, 30.0, near_limit, np.array([29.9])) == 30.0


def test_a_game_ends_its_rallies_at_rest():
    calls = [call(10.0, "p1"), call(40.0, "p1", "left")]
    ball = moving((10, 20, 0.5), (20.1, 36, 0.01), (40, 50, 0.5))
    late = build_games(calls, TIMES, ball.t, last_t=599.9)[0].rallies[0]
    early = build_games(calls, TIMES, ball.t, ball_at_rest(ball, HEIGHT), last_t=599.9)[0]
    assert late.end_t == pytest.approx(36.0)
    assert early.rallies[0].end_t == pytest.approx(20.0 + REST_LAG_S)
    assert early.rallies[1].start_t == 40.0
