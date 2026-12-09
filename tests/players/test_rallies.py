"""Rallies from serves: each rally's end and the games of the game log (DESIGN 6.6 step 9, 6.9)."""

import numpy as np
import pytest

from dinkdata.players.rallies import MAX_RALLY_S, ServeCall, build_games, rally_end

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
    ball = np.arange(10.1, 31.0, 0.5)
    assert rally_end(10.0, 30.0, ball, gap=1.5) == pytest.approx(29.6)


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


def test_a_settled_rallys_confidence_is_its_serve_or_winner_confidence_whichever_is_lower():
    calls = [call(20.0, "p1", conf=0.95), call(50.0, "p3", conf=0.6)]
    first, last = build_games(calls, TIMES, None, last_t=599.9)[0].rallies
    assert first.conf == pytest.approx(0.9)
    assert last.conf == pytest.approx(0.6)
