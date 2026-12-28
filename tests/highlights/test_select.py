"""The rule-based reel selector: which rallies go in each player's reel (DESIGN 3.3, 6.12)."""

from collections.abc import Sequence

import pytest

from dinkdata.contracts.events import EndReason
from dinkdata.contracts.game_log import EventLog, Rally
from dinkdata.contracts.highlights import ClipReason
from dinkdata.highlights.select import (
    FINAL_BONUS,
    MAX_CLIPS,
    MAX_REEL_S,
    SERVE_WON_BONUS,
    select_rallies,
)
from dinkdata.serves.sequence import RULES_CONF
from tests.stats.logs import bounce, hit, unseen_bounce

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


# Winners and aces, behind the `winners` switch. As in tests/stats/logs.py, team A stands at the
# near end, so p1's serve from the right lands around (5, 8) and p3's return around (10, 40).

SERVE_AND_RETURN = (hit("p1", 1), bounce(5, 8), hit("p3", 2), bounce(10, 40))
WINNER = (*SERVE_AND_RETURN, hit("p2", 3), bounce(4, 6))
"""p2 hits a winner off the return."""
ACE = (hit("p1", 1), bounce(5, 8))
"""Nobody touches p1's serve."""


def play(events: EventLog, rally_id: str, *shots: dict, end: EndReason | None = None) -> Rally:
    """Give a rally of `events` these hits and bounces, spread evenly over it, and its end."""
    game = next(g for g in events.games if rally_id.startswith(f"{g.id}_"))
    i = next(i for i, r in enumerate(game.rallies) if r.id == rally_id)
    raw = game.rallies[i].model_dump(by_alias=True)
    step = 1 / (len(shots) + 1)
    seconds, frames = raw["end_t"] - raw["start_t"], raw["end_frame"] - raw["start_frame"]
    raw["end_reason"] = end
    raw["events"] = [
        {
            "id": f"{rally_id}_e{k}",
            "t": raw["start_t"] + seconds * step * k,
            "frame": raw["start_frame"] + int(frames * step * k),
        }
        | shot
        for k, shot in enumerate(shots, start=1)
    ]
    game.rallies[i] = Rally.model_validate(raw)
    return game.rallies[i]


def game_with_shots(
    *shots: dict, end: EndReason | None = None, winner: str | None = "A"
) -> EventLog:
    """A game whose first rally, on p1's serve, has these shots. The other two have none."""
    events = log([(0, 10, "p1", winner), (20, 30, "p3", None), (40, 50, "p3", None)])
    play(events, "g1_r1", *shots, end=end)
    return events


def reasons_of(events: EventLog, rally_id: str = "g1_r1") -> dict[str, list[ClipReason]]:
    """Each player's reasons for one rally with winners and aces on."""
    picks = select_rallies(events, winners=True).picks
    return {p.player_id: p.reasons for p in picks if p.rally_id == rally_id}


def test_a_winner_counts_for_the_player_who_hit_it_only():
    events = game_with_shots(*WINNER, end="double_bounce")
    assert reasons_of(events) == {
        "p1": ["long_rally", "serve_won"],
        "p2": ["long_rally", "winner"],
        "p3": ["long_rally"],
        "p4": ["long_rally"],
    }
    (pick, *_) = picks_of(select_rallies(events, winners=True), "p2")
    assert pick.score == pytest.approx(1 + 1)


def test_an_ace_replaces_the_winner_reason_and_adds_the_bonus_once():
    events = game_with_shots(*ACE, end="double_bounce")
    assert reasons_of(events) == {
        "p1": ["long_rally", "serve_won", "ace"],
        "p2": ["long_rally"],
        "p3": ["long_rally"],
        "p4": ["long_rally"],
    }
    (pick, *_) = picks_of(select_rallies(events, winners=True), "p1")
    assert pick.score == pytest.approx(1 + 0.5 + 1)


def test_a_winner_is_reason_enough_to_pick_a_short_rally():
    events = log([(0, 10, "p1", "B"), (20, 22, "p1", "A"), (40, 50, "p3", None)])
    play(events, "g1_r2", *WINNER, end="double_bounce")
    assert reasons_of(events, "g1_r2") == {"p1": ["serve_won"], "p2": ["winner"]}


NO_WINNER = {
    "touched serve": game_with_shots(*ACE, end="unreturned"),
    "serve touched and hit out": game_with_shots(*ACE, hit("p3", 2), bounce(5, -3), end="out"),
    "unknown hitter": game_with_shots(
        *SERVE_AND_RETURN, hit(None, 3), bounce(4, 6), end="double_bounce"
    ),
    "unknown rally winner": game_with_shots(*WINNER, end="double_bounce", winner=None),
    "unseen bounce": game_with_shots(*SERVE_AND_RETURN, hit("p2", 3), unseen_bounce()),
    "no bounce": game_with_shots(*SERVE_AND_RETURN, hit("p2", 3)),
    "unreviewed close call": game_with_shots(
        *SERVE_AND_RETURN, hit("p2", 3), bounce(4, 1, close_call=True)
    ),
    "unsure hit": game_with_shots(
        *SERVE_AND_RETURN, hit("p2", 3, conf=0.49), bounce(4, 6), end="double_bounce"
    ),
    "unsure bounce": game_with_shots(*SERVE_AND_RETURN, hit("p2", 3), bounce(4, 6, conf=0.49)),
    "the losing team's last shot": game_with_shots(*WINNER, end="fault", winner="B"),
    "no events": game_with_shots(),
}


@pytest.mark.parametrize("events", NO_WINNER.values(), ids=NO_WINNER.keys())
def test_a_rally_without_a_known_winner_is_picked_as_before(events):
    """No `winner` or `ace`, and the rally keeps its other reasons and score."""
    selection = select_rallies(events, winners=True)
    assert "g1_r1" in {p.rally_id for p in selection.picks}
    assert selection == select_rallies(events)


def test_an_ace_by_an_unknown_server_gives_no_reason():
    """`judge_winner` leaves it out for both partners, because `server` is only a guess."""
    events = game_with_shots(*ACE, end="double_bounce")
    events.games[0].rallies[0].serve.conf = 0.25
    assert select_rallies(events, winners=True) == select_rallies(events)


def test_an_unsure_rally_gives_no_winner():
    events = game_with_shots(*WINNER, end="double_bounce")
    events.games[0].rallies[0].winner_source = "ball"
    events.games[0].rallies[0].conf = 0.49
    assert select_rallies(events, winners=True) == select_rallies(events)


def test_a_confidence_of_a_half_is_enough_for_a_winner():
    shots = (*SERVE_AND_RETURN, hit("p2", 3, conf=0.5), bounce(4, 6))
    assert "winner" in reasons_of(game_with_shots(*shots, end="double_bounce"))["p2"]


def test_a_rally_only_the_side_out_rules_decide_gives_no_winner():
    """A win that only the rules suggest never picks a clip (DESIGN 6.12). The same confidence
    from the ball is enough."""
    events = game_with_shots(*WINNER, end="double_bounce")
    rally = events.games[0].rallies[0]
    rally.conf = RULES_CONF
    assert select_rallies(events, winners=True) == select_rallies(events)
    rally.winner_source = "ball"
    assert "winner" in reasons_of(events)["p2"]


def test_a_double_bounce_is_a_winner_even_when_the_bounce_has_no_position():
    """The end says the ball bounced twice, so the stats count it too (docs/STATS.md)."""
    shots = (*SERVE_AND_RETURN, hit("p2", 3), unseen_bounce())
    assert "winner" in reasons_of(game_with_shots(*shots, end="double_bounce"))["p2"]


def test_a_replay_is_never_picked_with_winners_on():
    """A replay has no `winner_team` (the contract), so only its long rally could pick it."""
    events = game_with_shots(*WINNER, winner=None)
    events.games[0].rallies[0].replay = True
    assert not reasons_of(events)


def test_a_short_ace_beats_a_rally_of_usual_length_but_not_a_much_longer_one():
    """Eight 5 s rallies, p1's 2 s ace and a 20 s final rally compete for 8 clips."""
    rallies = [(i * 30.0, i * 30.0 + 5, "p1", "B") for i in range(8)]
    events = log([*rallies, (240, 242, "p1", "A"), (270, 290, "p3", None)])
    play(events, "g1_r9", *ACE, end="double_bounce")

    before = {p.rally_id for p in picks_of(select_rallies(events), "p1")}
    after = {p.rally_id: p.score for p in picks_of(select_rallies(events, winners=True), "p1")}

    assert len(before) == len(after) == MAX_CLIPS
    assert "g1_r9" not in before
    assert after["g1_r9"] == pytest.approx(2 / 5 + 0.5 + 1)
    assert after["g1_r10"] == pytest.approx(20 / 5 + 0.5)
    assert after["g1_r1"] == pytest.approx(1)


def test_a_reel_with_winners_keeps_the_clip_limit():
    events = log([(i * 20.0, i * 20.0 + 5, "p1", "A") for i in range(12)])
    for i in range(1, 13):
        play(events, f"g1_r{i}", *WINNER, end="double_bounce")
    assert len(picks_of(select_rallies(events, winners=True), "p2")) == MAX_CLIPS


def test_a_reel_with_winners_keeps_the_length_limit():
    events = log([(i * 60.0, i * 60.0 + 30, "p1", "A") for i in range(6)])
    for i in range(1, 7):
        play(events, f"g1_r{i}", *WINNER, end="double_bounce")
    reel = picks_of(select_rallies(events, winners=True), "p2")
    assert len(reel) * (30 + 2.5) <= MAX_REEL_S
    assert len(reel) == 2


def test_with_the_switch_off_the_reels_are_the_m2_reels():
    """The exact picks of the M2 rules, for a game with a winner and an ace in it."""
    events = log([(0, 10, "p1", "A"), (20, 24, "p1", "A"), (40, 50, "p3", "B")])
    play(events, "g1_r1", *WINNER, end="double_bounce")
    play(events, "g1_r2", *ACE, end="double_bounce")
    picks = [(p.player_id, p.rally_id, p.reasons, p.score) for p in select_rallies(events).picks]
    last = ["long_rally", "final_rally"]
    assert picks == [
        ("p1", "g1_r1", ["long_rally", "serve_won"], 1.5),
        ("p1", "g1_r2", ["serve_won"], pytest.approx(0.9)),
        ("p1", "g1_r3", last, 1.5),
        ("p2", "g1_r1", ["long_rally"], 1.0),
        ("p2", "g1_r3", last, 1.5),
        ("p3", "g1_r1", ["long_rally"], 1.0),
        ("p3", "g1_r3", ["long_rally", "serve_won", "final_rally"], 2.0),
        ("p4", "g1_r1", ["long_rally"], 1.0),
        ("p4", "g1_r3", last, 1.5),
    ]
