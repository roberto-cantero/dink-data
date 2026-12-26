"""Picking a rally's winner from the ball's answer and the serves' answer (DESIGN 6.8, 6.9)."""

from typing import Literal

import pytest

from dinkdata.contracts.common import Team
from dinkdata.contracts.game_log import EventLog, Rally
from dinkdata.serves.pick import WinnerRule, pick_winner
from dinkdata.serves.sequence import RULES_CONF, SETTLED_CONF, Winner

TEAM_CONF = 0.95
"""Confidence in the serving team. The rallies stage writes it when the serves name no winner."""

BALL_FIRST = WinnerRule(first="ball", ball_min_conf=0.6, clear_gap_s=15.0)
SERVES_FIRST = WinnerRule(first="serves", ball_min_conf=0.6, clear_gap_s=15.0)
BOTH_ORDERS = pytest.mark.parametrize("rule", [BALL_FIRST, SERVES_FIRST], ids=["ball", "serves"])


def rally(
    n: int,
    start: float,
    server: str,
    side: str,
    winner: str | None,
    conf: float,
    *,
    serve_conf: float = 0.9,
    **changes: object,
) -> dict:
    """A 10-second rally as the rallies stage writes it, with no events yet."""
    end = start + 10
    return {
        "id": f"g1_r{n}",
        "start_t": start,
        "end_t": end,
        "start_frame": int(start * 10),
        "end_frame": int(end * 10),
        "serve": {"server": server, "side": side, "receiver": None, "conf": serve_conf},
        "winner_team": winner,
        "winner_source": None if winner is None else "next_serve",
        "replay": False,
        "end_reason": None,
        "reviewed": False,
        "conf": conf,
        "events": [],
    } | changes


def game(*rallies: dict) -> list[Rally]:
    log = {
        "schema": "dinkdata.events/v3",
        "video": {
            "id": "v_0123456789abcdef",
            "fps_nominal": 30,
            "frames": "f.parquet",
            "dropped_frames": 0,
        },
        "camera": None,
        "players": [
            {"id": p, "team": t, "label": f"Player {p[1]}", "crop": None}
            for p, t in (("p1", "A"), ("p2", "A"), ("p3", "B"), ("p4", "B"))
        ],
        "segments": [],
        "games": [
            {
                "id": "g1",
                "start_frame": rallies[0]["start_frame"],
                "end_frame": rallies[-1]["end_frame"],
                "start_t": rallies[0]["start_t"],
                "end_t": rallies[-1]["end_t"],
                "rallies": list(rallies),
            }
        ],
    }
    return EventLog.model_validate(log).games[0].rallies


# Team A loses its first serve, so p3 serves next and the rally is settled. Then p3's partner
# serves, which the rules read as a loss with server 1. Then p3 again, which fits a missed
# side-out and a missed swap equally, so the serves name no winner. The last rally has no next
# serve.
SETTLED, PARTNER_NEXT, CANT_TELL, LAST = GAME = game(
    rally(1, 0, "p1", "right", "B", SETTLED_CONF),
    rally(2, 20, "p3", "right", "A", RULES_CONF),
    rally(3, 40, "p4", "left", None, TEAM_CONF),
    rally(4, 60, "p3", "left", None, TEAM_CONF),
)


NEXT = rally(2, 20, "p3", "right", None, TEAM_CONF)


def pick(
    here: Rally, after: Rally | None, team: Team | None, conf: float, rule: WinnerRule
) -> Winner:
    return pick_winner(here, after, ball_team=team, ball_conf=conf, rule=rule)


def picked(winner: Winner) -> tuple[Team | None, Literal["next_serve", "ball", "label"] | None]:
    return winner.team, winner.source


# Only one side has an answer.


@BOTH_ORDERS
def test_only_the_serves_have_an_answer(rule):
    winner = pick(SETTLED, PARTNER_NEXT, None, 0.0, rule)
    assert winner == Winner("B", "next_serve", SETTLED_CONF)


@BOTH_ORDERS
def test_only_the_ball_has_an_answer(rule):
    assert pick(CANT_TELL, LAST, "A", 0.8, rule) == Winner("A", "ball", 0.8)


@BOTH_ORDERS
def test_the_ball_decides_a_games_last_rally(rule):
    assert pick(LAST, None, "B", 0.8, rule) == Winner("B", "ball", 0.8)


@BOTH_ORDERS
def test_an_unsure_ball_still_answers_when_the_serves_dont(rule):
    assert pick(LAST, None, "B", 0.2, rule) == Winner("B", "ball", 0.2)


def test_the_balls_winner_is_never_surer_than_the_rally_was():
    """The rally's conf also covers the serving team. A sure ball doesn't settle that."""
    (doubtful,) = game(rally(1, 0, "p1", "right", None, 0.4))
    assert pick(doubtful, None, "B", 0.8, BALL_FIRST) == Winner("B", "ball", 0.4)


# Neither side has an answer.


@BOTH_ORDERS
def test_the_winner_stays_unknown_when_neither_side_has_an_answer(rule):
    """The rally keeps its conf, because its serve is no less sure than before."""
    assert pick(CANT_TELL, LAST, None, 0.0, rule) == Winner(None, None, TEAM_CONF)
    assert pick(LAST, None, None, 0.0, rule) == Winner(None, None, TEAM_CONF)


# Both sides agree.


def test_when_both_agree_the_source_is_the_side_that_goes_first():
    assert picked(pick(SETTLED, PARTNER_NEXT, "B", 0.8, BALL_FIRST)) == ("B", "ball")
    assert picked(pick(SETTLED, PARTNER_NEXT, "B", 0.8, SERVES_FIRST)) == ("B", "next_serve")


@BOTH_ORDERS
@pytest.mark.parametrize("ball_conf", [0.0, 0.2, 0.8])
def test_agreement_never_lowers_the_conf(rule, ball_conf):
    assert pick(SETTLED, PARTNER_NEXT, "B", ball_conf, rule).conf == SETTLED_CONF


@BOTH_ORDERS
def test_a_ball_that_agrees_lifts_a_rally_where_the_partner_serves_next(rule):
    winner = pick(PARTNER_NEXT, CANT_TELL, "A", 0.8, rule)
    assert winner == Winner("A", "ball", 0.8)


@pytest.mark.parametrize(("serve_conf", "conf"), [(0.7, 0.7), (0.3, RULES_CONF)])
def test_agreement_lifts_the_conf_to_the_serves_conf_at_most(serve_conf, conf):
    """The ball can't fix a wrong serving team. `serve.conf`, how sure the server is, stands in for
    how sure the team is, which the game log doesn't keep."""
    here, after = game(
        rally(1, 0, "p3", "right", "A", RULES_CONF, serve_conf=serve_conf),
        rally(2, 20, "p4", "left", None, TEAM_CONF),
    )
    assert pick(here, after, "A", 0.8, BALL_FIRST).conf == conf


# The two sides disagree.


def test_a_disagreement_on_a_clearly_settled_rally_goes_to_the_side_that_goes_first():
    ball = pick(SETTLED, PARTNER_NEXT, "A", 0.8, BALL_FIRST)
    serves = pick(SETTLED, PARTNER_NEXT, "A", 0.8, SERVES_FIRST)
    assert picked(ball) == ("A", "ball")
    assert picked(serves) == ("B", "next_serve")
    assert ball.conf == pytest.approx(0.8 * 0.1)
    assert serves.conf == pytest.approx(0.9 * 0.2)


@BOTH_ORDERS
@pytest.mark.parametrize("ball_conf", [0.2, 0.55, 0.8])
def test_the_ball_decides_when_the_partner_serves_next_even_when_unsure(rule, ball_conf):
    """The serves can't tell there, so their guess from the rules never beats the ball."""
    winner = pick(PARTNER_NEXT, CANT_TELL, "B", ball_conf, rule)
    assert picked(winner) == ("B", "ball")
    assert winner.conf == pytest.approx(min(ball_conf, 0.5) * 0.5)


@BOTH_ORDERS
@pytest.mark.parametrize("unknown", [0, 1])
def test_the_ball_decides_when_the_same_team_serves_next_and_a_server_is_unknown(rule, unknown):
    """The next serve may be the partner's, so the serves can't tell here either."""
    confs = [0.9, 0.9]
    confs[unknown] = 0.3
    here, after = game(
        rally(1, 0, "p1", "right", "A", RULES_CONF, serve_conf=confs[0]),
        rally(2, 20, "p1", "left", None, TEAM_CONF, serve_conf=confs[1]),
    )
    assert picked(pick(here, after, "B", 0.2, rule)) == ("B", "ball")


@BOTH_ORDERS
def test_an_unsure_ball_loses_to_a_settled_rally_even_when_the_serving_team_is_doubtful(rule):
    """The rally's conf is low because of the team, but the next serve still settles it."""
    here, after = game(rally(1, 0, "p1", "right", "B", 0.4), NEXT)
    assert picked(pick(here, after, "A", 0.2, rule)) == ("B", "next_serve")


@BOTH_ORDERS
def test_an_unsure_ball_loses_to_the_serves_and_costs_little(rule):
    winner = pick(SETTLED, PARTNER_NEXT, "A", 0.2, rule)
    assert picked(winner) == ("B", "next_serve")
    assert winner.conf == pytest.approx(0.9 * 0.8)


def test_a_ball_at_exactly_its_threshold_is_sure():
    assert pick(SETTLED, PARTNER_NEXT, "A", 0.6, BALL_FIRST).source == "ball"


@BOTH_ORDERS
@pytest.mark.parametrize("next_server", ["p3", "p2"], ids=["settled", "partner_next"])
@pytest.mark.parametrize("here_conf", [0.3, RULES_CONF, SETTLED_CONF])
@pytest.mark.parametrize("ball_conf", [0.05, 0.5, 0.8, 0.95, 1.0])
def test_a_disagreement_always_lowers_the_conf(rule, next_server, here_conf, ball_conf):
    """A ball at 0.5 or more also puts the rally under 0.5."""
    here, after = game(
        rally(1, 0, "p1", "right", "B", here_conf),
        rally(2, 20, next_server, "right", None, TEAM_CONF),
    )
    conf = pick(here, after, "A", ball_conf, rule).conf
    assert conf < here_conf
    assert ball_conf < 0.5 or conf < 0.5


@BOTH_ORDERS
def test_a_ball_at_zero_that_disagrees(rule):
    """It changes nothing where the serves decide. Where they can't, it decides with conf 0."""
    settled = pick(SETTLED, PARTNER_NEXT, "A", 0.0, rule)
    assert settled == Winner("B", "next_serve", SETTLED_CONF)
    assert pick(PARTNER_NEXT, CANT_TELL, "B", 0.0, rule) == Winner("B", "ball", 0.0)


def test_a_ball_that_decides_counts_for_no_more_than_the_rally_did():
    here, after = game(rally(1, 0, "p1", "right", "B", 0.3), NEXT)
    assert pick(here, after, "A", 0.95, BALL_FIRST).conf == pytest.approx(0.3 * 0.7)


# What the serves settle clearly. Only then do they go before a sure ball that disagrees.


def source_against_a_sure_ball(*rallies: dict) -> str | None:
    here, after = game(*rallies)
    return pick(here, after, "A", 0.8, SERVES_FIRST).source


def test_the_serves_go_first_up_to_the_longest_clear_gap():
    """A longer gap may hide a serve the run missed. The rally ends at 10 s."""
    here = rally(1, 0, "p1", "right", "B", SETTLED_CONF)
    at_limit = rally(2, 25, "p3", "right", None, TEAM_CONF)
    past_it = rally(2, 25.1, "p3", "right", None, TEAM_CONF)
    assert source_against_a_sure_ball(here, at_limit) == "next_serve"
    assert source_against_a_sure_ball(here, past_it) == "ball"


def test_the_gap_doesnt_count_the_rallys_own_length():
    long_rally = rally(1, 0, "p1", "right", "B", SETTLED_CONF, end_t=40, end_frame=400)
    after = rally(2, 50, "p3", "right", None, TEAM_CONF)
    assert source_against_a_sure_ball(long_rally, after) == "next_serve"


@pytest.mark.parametrize("unknown", [0, 1])
def test_an_unknown_server_on_either_serve_isnt_clear(unknown):
    confs = [0.9, 0.9]
    confs[unknown] = 0.3
    here = rally(1, 0, "p1", "right", "B", SETTLED_CONF, serve_conf=confs[0])
    after = rally(2, 20, "p3", "right", None, TEAM_CONF, serve_conf=confs[1])
    assert source_against_a_sure_ball(here, after) == "ball"


def test_a_doubtful_serving_team_isnt_clear():
    """The rally's conf is under what a settled winner gets, because the team was unsure."""
    here = rally(1, 0, "p1", "right", "B", 0.4)
    assert source_against_a_sure_ball(here, NEXT) == "ball"


# Rallies the function can't pick for.


@BOTH_ORDERS
def test_a_replay_has_no_winner_even_when_the_ball_names_one(rule):
    here, after = game(rally(1, 0, "p1", "right", None, TEAM_CONF, replay=True), NEXT)
    assert pick(here, after, "B", 0.8, rule) == Winner(None, None, TEAM_CONF)


@pytest.mark.parametrize("source", ["ball", "label"])
def test_a_winner_that_isnt_from_the_serves_is_refused(source):
    """An events stage that reads back its own game log would take the ball's old winner for
    the serves'."""
    here, after = game(rally(1, 0, "p1", "right", "B", 0.8, winner_source=source), NEXT)
    with pytest.raises(ValueError, match="g1_r1"):
        pick(here, after, "B", 0.8, BALL_FIRST)
