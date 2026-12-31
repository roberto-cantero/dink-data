"""The serve sequence: games from serves, and each rally's winner from the next serve."""

from dataclasses import replace

import pytest

from dinkdata.contracts.games import KNOWN_SERVER_CONF
from dinkdata.players.rallies import ServeCall
from dinkdata.serves.sequence import (
    RULES_CONF,
    SETTLED_CONF,
    rally_winners,
    split_games,
)


def serve(
    t: float, server: str, side: str = "right", half: str | None = None, conf: float = 1.0
) -> ServeCall:
    """A serve as the rallies stage calls it, with `serve.conf` and a known serving team. Team A
    stands near unless `half` says otherwise."""
    team_a_near = server in ("p1", "p2")
    return ServeCall(
        t=t,
        server=server,  # type: ignore[arg-type]
        side=side,  # type: ignore[arg-type]
        half=half or ("near" if team_a_near else "far"),  # type: ignore[arg-type]
        frame=int(t * 10),
        receiver=None,
        conf=conf,
        team_conf=1.0,
        formation_start_t=t - 1.0,
    )


def test_serves_in_one_end_with_short_gaps_are_one_game():
    serves = [serve(0, "p1"), serve(20, "p1", "left"), serve(40, "p3")]
    assert split_games(serves) == [serves]


def test_teams_switching_ends_start_a_new_game():
    game1 = [serve(0, "p1"), serve(20, "p3")]
    # Team A now stands far: p1 serves from the far half.
    game2 = [serve(100, "p1", half="far"), serve(120, "p3", half="near")]
    assert split_games(game1 + game2) == [game1, game2]


def test_one_serve_that_seems_to_switch_ends_is_an_identity_slip_not_a_new_game():
    """p3 named at a near serve once, between two normal serves: the ids slipped."""
    serves = [serve(0, "p1"), serve(20, "p3", half="near"), serve(40, "p1")]
    assert split_games(serves) == [serves]


def test_a_long_break_without_switching_ends_starts_a_new_game():
    game1 = [serve(0, "p1"), serve(20, "p3")]
    game2 = [serve(400, "p1"), serve(420, "p3")]
    assert split_games(game1 + game2) == [game1, game2]


def test_the_other_team_serving_next_means_the_serving_team_lost():
    (first, last) = rally_winners([serve(0, "p1"), serve(20, "p3")])
    assert (first.team, first.source) == ("B", "next_serve")
    assert first.conf == pytest.approx(SETTLED_CONF)
    assert (last.team, last.source) == (None, None)


def test_the_same_server_from_the_other_side_means_the_serving_team_won():
    first, _ = rally_winners([serve(0, "p1"), serve(20, "p1", "left")])
    assert (first.team, first.source, first.conf) == ("A", "next_serve", SETTLED_CONF)


def test_the_partner_serving_after_server_1_is_a_loss_by_the_rules_with_low_confidence():
    """At the game's start team A has only server 2, so after its side-out team B's first
    server is server 1. When p4 follows p3, the rules say p3 lost as server 1, but a team
    that won and forgot to swap looks the same."""
    winners = rally_winners(
        [serve(0, "p1"), serve(20, "p3"), serve(40, "p4", "left"), serve(60, "p1")]
    )
    assert (winners[1].team, winners[1].source) == ("A", "next_serve")
    assert winners[1].conf == pytest.approx(RULES_CONF)


def test_when_the_rules_cant_tell_the_winner_stays_unknown():
    """After server 2 the partner serving fits a missed side-out and a missed swap equally."""
    winners = rally_winners(
        [serve(0, "p1"), serve(20, "p3"), serve(40, "p4", "left"), serve(60, "p3", "left")]
    )
    assert (winners[2].team, winners[2].source) == (None, None)


@pytest.mark.parametrize("unknown", [0, 1])
def test_the_same_team_serving_next_with_an_unknown_server_is_unsettled(unknown):
    """The ids say p1 served twice, but one of the two servers is unknown (`serve.conf` below
    0.5), so the next serve may be the partner's. The rally is unsettled, not guessed to be
    settled: it keeps the rules' winner with the low confidence."""
    serves = [serve(0, "p1"), serve(20, "p1", "left")]
    serves[unknown] = serve(serves[unknown].t, "p1", serves[unknown].side, conf=0.3)
    first, _ = rally_winners(serves)
    assert (first.team, first.source) == ("A", "next_serve")
    assert first.conf == pytest.approx(RULES_CONF)


def test_the_other_team_serving_next_settles_the_rally_even_with_unknown_servers():
    """Which partner served doesn't matter when the serve passes to the other team."""
    first, _ = rally_winners([serve(0, "p1", conf=0.3), serve(20, "p3", conf=0.3)])
    assert (first.team, first.conf) == ("B", SETTLED_CONF)


def test_a_server_at_exactly_the_known_confidence_is_known():
    first, _ = rally_winners([serve(0, "p1", conf=KNOWN_SERVER_CONF), serve(20, "p1", "left")])
    assert first.conf == pytest.approx(SETTLED_CONF)


def test_a_game_with_no_serves_has_no_winners():
    assert rally_winners([]) == []


def unknown_team(t: float, server: str = "p1", half: str | None = None) -> ServeCall:
    """A rally that play shows while nothing shows who served (#340)."""
    return replace(serve(t, server, half=half, conf=0.0), team_conf=0.0)


def test_a_serve_from_an_unknown_team_names_no_winner_for_its_rally_or_the_one_before():
    winners = rally_winners(
        [serve(0, "p1"), serve(20, "p3"), unknown_team(40), serve(60, "p1"), serve(80, "p3")]
    )
    assert [w.team for w in winners] == ["B", None, None, "B", None]
    assert [w.conf for w in winners[1:3]] == [0.0, 0.0]


def test_an_unknown_team_changes_no_other_winner_whatever_its_best_guess():
    around = [serve(0, "p1"), serve(20, "p3"), serve(60, "p4", "left"), serve(80, "p1")]
    for guess in ("p1", "p2", "p3", "p4"):
        winners = rally_winners([*around[:2], unknown_team(40, guess), *around[2:]])
        assert [w.team for w in winners[:3]] == ["B", None, None]
        assert winners[3].team == "A"


def test_serves_from_an_unknown_team_never_split_a_game():
    serves = [
        serve(0, "p1"), serve(20, "p3"), unknown_team(40, half="far"),
        unknown_team(60, half="far"), serve(80, "p1"), serve(100, "p3"),
    ]  # fmt: skip
    assert split_games(serves) == [serves]


def test_an_end_switch_shows_past_a_serve_from_an_unknown_team():
    """The unknown serve can belong to either game, and stays with the one before."""
    game1 = [serve(0, "p1"), serve(20, "p3"), unknown_team(40)]
    game2 = [serve(100, "p1", half="far"), unknown_team(110), serve(120, "p3", half="near")]
    assert split_games(game1 + game2) == [game1, game2]


def test_a_break_before_a_serve_from_an_unknown_team_still_starts_a_game():
    game1 = [serve(0, "p1"), serve(20, "p3")]
    game2 = [unknown_team(400), serve(420, "p1", half="far"), serve(440, "p3", half="near")]
    assert split_games(game1 + game2) == [game1, game2]
