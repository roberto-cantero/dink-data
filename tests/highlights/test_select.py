"""The rule-based reel selector: which rallies go in each player's reel (DESIGN 3.3, 6.12)."""

from collections.abc import Sequence

import pytest

from dinkdata.contracts.game_log import EventLog
from dinkdata.highlights.select import (
    FINAL_BONUS,
    MAX_CLIPS,
    MAX_REEL_S,
    SERVE_WON_BONUS,
    select_rallies,
)
from dinkdata.serves.sequence import RULES_CONF

VIDEO = "v_0123456789abcdef"


def log(*games: Sequence[tuple[float, float, str, str | None]], conf: float = 0.9) -> EventLog:
    """A game log. Each game is a list of rallies as (start_t, end_t, server, winner_team)."""
    out = []
    frame = 0
    for g, rallies in enumerate(games, start=1):
        rows = []
        for r, (start, end, server, winner) in enumerate(rallies, start=1):
            rows.append(
                {
                    "id": f"g{g}_r{r}",
                    "start_t": start,
                    "end_t": end,
                    "start_frame": round(start * 30),
                    "end_frame": round(end * 30),
                    "serve": {"server": server, "side": "right", "receiver": None, "conf": 0.9},
                    "winner_team": winner,
                    "winner_source": None if winner is None else "next_serve",
                    "replay": False,
                    "end_reason": None,
                    "reviewed": False,
                    "conf": conf,
                    "events": [],
                }
            )
            frame = max(frame, round(end * 30))
        out.append(
            {
                "id": f"g{g}",
                "start_frame": rows[0]["start_frame"],
                "end_frame": rows[-1]["end_frame"],
                "start_t": rows[0]["start_t"],
                "end_t": rows[-1]["end_t"],
                "rallies": rows,
            }
        )
    players = [{"id": p, "team": "A" if p in ("p1", "p2") else "B", "label": f"Player {p[1]}",
                "crop": None} for p in ("p1", "p2", "p3", "p4")]  # fmt: skip
    return EventLog.model_validate(
        {
            "schema": "dinkdata.events/v3",
            "video": {"id": VIDEO, "fps_nominal": 30, "frames": "f.parquet", "dropped_frames": 0},
            "camera": None,
            "players": players,
            "segments": [],
            "games": out,
        }
    )


def picks_of(selection, player: str, game: str = "g1"):
    return [p for p in selection.picks if p.player_id == player and p.game_id == game]


def test_every_player_of_every_game_gets_picks():
    selection = select_rallies(log([(0, 10, "p1", "B"), (20, 30, "p3", None)]))
    assert selection.video_id == VIDEO
    assert {(p.game_id, p.player_id) for p in selection.picks} == {
        ("g1", p) for p in ("p1", "p2", "p3", "p4")
    }


def test_a_rally_longer_than_the_games_median_is_a_long_rally():
    selection = select_rallies(
        log([(0, 5, "p1", "B"), (20, 40, "p3", "A"), (50, 55, "p1", "B"), (60, 62, "p3", None)])
    )
    (pick,) = [p for p in picks_of(selection, "p2") if p.rally_id == "g1_r2"]
    assert pick.reasons == ["long_rally"]
    assert pick.score == pytest.approx(20 / 5)


def test_a_rally_won_on_the_players_own_serve_scores_for_that_player_only():
    selection = select_rallies(log([(0, 5, "p1", "A"), (20, 25, "p1", "B"), (30, 31, "p3", None)]))
    (mine,) = [p for p in picks_of(selection, "p1") if p.rally_id == "g1_r1"]
    assert mine.reasons == ["long_rally", "serve_won"]
    assert mine.score == pytest.approx(1 + SERVE_WON_BONUS)
    assert not [p for p in picks_of(selection, "p2") if "serve_won" in p.reasons]


def test_a_win_on_an_unknown_servers_serve_earns_no_serve_bonus():
    """Below 0.5, `serve.server` is only the team's best guess (#189)."""
    game = log([(0, 5, "p1", "A"), (20, 25, "p1", "B")])
    game.games[0].rallies[0].serve.conf = 0.25
    selection = select_rallies(game)
    assert not [p for p in picks_of(selection, "p1") if "serve_won" in p.reasons]


def test_a_win_known_only_from_the_side_out_rules_earns_no_serve_bonus():
    """The partner serving next can't tell a loss from a forgotten swap (DESIGN 6.9), so the
    rally's confidence is at most RULES_CONF and the win doesn't count for the reel."""
    selection = select_rallies(log([(0, 5, "p1", "A"), (20, 25, "p1", "B")], conf=RULES_CONF))
    assert not [p for p in picks_of(selection, "p1") if "serve_won" in p.reasons]


def test_the_final_rally_gets_a_bonus():
    selection = select_rallies(log([(0, 5, "p1", "B"), (20, 21, "p3", None)]))
    (pick,) = [p for p in picks_of(selection, "p4") if p.rally_id == "g1_r2"]
    assert pick.reasons == ["final_rally"]
    assert pick.score == pytest.approx(1 / 3 + FINAL_BONUS)


def test_when_the_game_ends_on_a_replay_the_last_played_rally_is_the_final_rally():
    game_log = log([(0, 5, "p1", None), (10, 15, "p3", None), (20, 25, "p3", None)])
    game_log.games[0].rallies[-1].replay = True
    finals = {p.rally_id for p in select_rallies(game_log).picks if "final_rally" in p.reasons}
    assert finals == {"g1_r2"}


def test_a_short_rally_with_no_reason_is_left_out():
    selection = select_rallies(log([(0, 10, "p1", "B"), (20, 30, "p3", "A"), (40, 42, "p1", "B"),
                                    (50, 60, "p1", None)]))  # fmt: skip
    assert "g1_r3" not in {p.rally_id for p in picks_of(selection, "p3")}


def test_a_reel_keeps_the_best_clips_up_to_the_clip_limit():
    """p1 serves and wins every rally, so every rally is a serve_won clip for p1."""
    rallies = [(i * 20.0, i * 20.0 + 5 + i * 0.1, "p1", "A") for i in range(12)]
    selection = select_rallies(log(rallies))
    picked = picks_of(selection, "p1")
    assert len(picked) == MAX_CLIPS
    # The longest rallies win, so the earliest, shortest ones are left out.
    assert {p.rally_id for p in picked} == {f"g1_r{i}" for i in range(5, 13)}


def test_a_reel_stays_within_the_length_limit():
    rallies = [(i * 60.0, i * 60.0 + 30 + i, "p1", "B") for i in range(6)]
    selection = select_rallies(log(rallies))
    picked = picks_of(selection, "p3")
    clip_seconds = sum(30 + int(p.rally_id.split("r")[1]) - 1 + 2.5 for p in picked)
    assert clip_seconds <= MAX_REEL_S
    assert [p.rally_id for p in picked] == ["g1_r5", "g1_r6"]


def test_a_replay_is_never_picked():
    events = log([(0, 30, "p1", None), (40, 45, "p1", "B"), (50, 51, "p3", None)])
    events.games[0].rallies[0].replay = True
    selection = select_rallies(events)
    assert "g1_r1" not in {p.rally_id for p in selection.picks}
