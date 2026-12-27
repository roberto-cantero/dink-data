"""Which team gets serve stats, by the camera's framing and the end the team plays from
(docs/STATS.md, "Serve stats by framing and end").

In these logs team A (p1, p2) stands at the near end and team B (p3, p4) at the far end. Most tests
are about the rule, so they use a made-up list where only the far team on a camera that cuts the
corners fails. `test_stage.py` tests the list that ships.
"""

import pytest

from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.stats import LandingMap, Stats
from dinkdata.court.framing import Framing
from dinkdata.court.zones import Half, other_half
from dinkdata.stats import serve_ends
from dinkdata.stats.compute import compute_stats
from dinkdata.stats.serve_ends import ServeView
from tests.stats.logs import bounce, game_log, hit, rally, stat

RUN = "test-run"
SERVE_STATS = ("serve_in_pct", "serve_depth", "serve_faults")
OTHER_STATS = ("return_in_pct", "return_depth", "net_errors", "out_errors", "winners")

NEAR_SERVE = rally(
    hit("p1", 1),
    bounce(5, 8),
    hit("p3", 2),
    bounce(12, 38),
    hit("p1", 3),
    bounce(14, 6),
    bounce(14, 2),
    end="double_bounce",
)
"""p1 serves in from the near end, p3 returns in and p1 hits a winner."""
FAR_SERVE = rally(
    hit("p3", 1),
    bounce(15, 36),
    hit("p1", 2),
    bounce(8, 6),
    hit("p3", 3),
    bounce(6, 38),
    bounce(6, 42),
    end="double_bounce",
    server="p3",
    receiver="p1",
    winner="B",
)
"""The same rally from the far end: p3 serves, p1 returns and p3 hits a winner."""
FAR_FAULT = rally(hit("p3", 1), bounce(5, 36), end="out", server="p3", receiver="p1", winner="A")
"""p3 serves out from the far end."""


@pytest.fixture(autouse=True)
def one_failing_pair(monkeypatch):
    pairs = {("all_corners", "near"), ("all_corners", "far"), ("corners_cut", "near")}
    monkeypatch.setattr(serve_ends, "SERVE_STATS_SHIP", frozenset(pairs))


def view(log: EventLog, framing: Framing, *a_halves: Half) -> ServeView:
    """Team A's half in each rally of the log, near for the rallies `a_halves` doesn't reach."""
    rallies = [r for g in log.games for r in g.rallies]
    a_half: dict[str, Half] = {r.id: "near" for r in rallies}
    a_half |= zip((r.id for r in rallies), a_halves, strict=False)
    return ServeView(framing, {r: {"A": a, "B": other_half(a)} for r, a in a_half.items()})


def run(framing: Framing, *rallies: dict, a_halves: tuple[Half, ...] = ()) -> Stats:
    log = game_log(list(rallies))
    return compute_stats(log, RUN, view(log, framing, *a_halves))


def test_the_far_team_gets_no_serve_stats_when_the_corners_are_cut():
    stats = run("corners_cut", NEAR_SERVE, FAR_SERVE)
    for player in ("p3", "p4"):
        for name in SERVE_STATS:
            s = stat(stats, name, player)
            assert (s.shipped, s.reason) == (False, "low_attribution_conf"), (player, name)


def test_the_near_team_in_the_same_game_keeps_its_serve_stats():
    stats = run("corners_cut", NEAR_SERVE, FAR_SERVE)
    pct = stat(stats, "serve_in_pct", "p1")
    assert (pct.num, pct.den, pct.shipped) == (1, 1, True)
    assert stat(stats, "serve_depth", "p1").shipped
    assert stat(stats, "serve_faults", "p1").shipped
    assert stat(stats, "serve_faults", "p2").shipped


def test_every_other_stat_of_the_far_team_stays():
    stats = run("corners_cut", NEAR_SERVE, FAR_SERVE)
    without_rule = compute_stats(game_log([NEAR_SERVE, FAR_SERVE]), RUN)
    for player in ("p3", "p4"):
        for name in OTHER_STATS:
            assert stat(stats, name, player) == stat(without_rule, name, player)
    assert stat(stats, "winners", "p3").value == 1


def test_both_teams_keep_their_serve_stats_when_all_corners_are_in_frame():
    log = game_log([NEAR_SERVE, FAR_SERVE, FAR_FAULT])
    assert compute_stats(log, RUN, view(log, "all_corners")) == compute_stats(log, RUN)


def test_a_team_that_serves_from_both_ends_loses_its_serve_stats_when_one_end_fails():
    # The teams change ends after two rallies, and both serve before and after.
    rallies = [NEAR_SERVE, FAR_SERVE, NEAR_SERVE, FAR_SERVE]
    stats = run("corners_cut", *rallies, a_halves=("near", "near", "far", "far"))
    for name in SERVE_STATS:
        for player in ("p1", "p2", "p3", "p4"):
            assert stat(stats, name, player).reason == "low_attribution_conf"


def test_a_team_that_never_serves_from_the_failing_end_it_moved_to_loses_its_serve_stats_too():
    # Only a team that wins rallies keeps serving. If team A kept its serve stats here, that would
    # show it won none after the change of ends (ADR 0019).
    rallies = [NEAR_SERVE, NEAR_SERVE, FAR_SERVE, FAR_SERVE]
    stats = run("corners_cut", *rallies, a_halves=("near", "near", "far", "far"))
    for name in SERVE_STATS:
        assert stat(stats, name, "p1").reason == "low_attribution_conf"
        assert stat(stats, name, "p3").reason == "low_attribution_conf"


def test_a_team_that_serves_from_both_ends_keeps_its_serve_stats_when_both_ends_pass():
    stats = run("all_corners", NEAR_SERVE, NEAR_SERVE, a_halves=("near", "far"))
    assert stat(stats, "serve_in_pct", "p1").den == 2


def test_each_game_is_judged_on_its_own():
    # The teams change ends between games.
    log = game_log([NEAR_SERVE, FAR_SERVE], [NEAR_SERVE, FAR_SERVE])
    stats = compute_stats(log, RUN, view(log, "corners_cut", "near", "near", "far", "far"))
    shipped = {
        (game, player): stat(stats, "serve_in_pct", player, game).shipped
        for game in ("g1", "g2")
        for player in ("p1", "p3")
    }
    assert shipped == {
        ("g1", "p1"): True,
        ("g1", "p3"): False,
        ("g2", "p1"): False,
        ("g2", "p3"): True,
    }


def test_the_far_teams_landing_map_loses_its_serves_and_keeps_its_returns():
    stats = run("corners_cut", NEAR_SERVE, FAR_SERVE)
    s = stat(stats, "landing_map", "p3")
    assert isinstance(s.value, LandingMap)
    assert (s.value.serve, s.value.return_) == ([], [(12, 38)])
    assert (s.shipped, s.conf) == (True, 0.9)


def test_a_far_landing_map_with_only_serves_says_the_server_is_unsure():
    stats = run("corners_cut", NEAR_SERVE, FAR_SERVE)
    s = stat(stats, "landing_map", "p4")
    assert (s.shipped, s.reason) == (False, "low_attribution_conf")


def test_how_often_the_far_team_served_doesnt_decide_whether_its_landing_map_ships():
    # Only the serving team scores, so a map that ships only after few serves would show who
    # lost (ADR 0019).
    few = run("corners_cut", *[NEAR_SERVE] * 4, FAR_SERVE)
    many = run("corners_cut", *[NEAR_SERVE] * 4, *[FAR_SERVE] * 20)
    assert stat(few, "landing_map", "p3").shipped
    assert stat(many, "landing_map", "p3").shipped


def test_the_far_teams_faults_dont_use_up_the_near_teams_limit():
    # 3 of 10 rallies are far serve faults, over the 15% of rallies a count can leave out.
    stats = run("corners_cut", *[NEAR_SERVE] * 7, *[FAR_FAULT] * 3)
    assert stat(stats, "serve_faults", "p1").shipped
    assert not stat(stats, "serve_faults", "p3").shipped


def test_who_won_doesnt_change_which_team_loses_its_serve_stats():
    far_lost = FAR_SERVE | {"winner_team": "A"}
    for far in (FAR_SERVE, far_lost, FAR_FAULT):
        stats = run("corners_cut", NEAR_SERVE, *[far] * 9)
        shipped = {p: stat(stats, "serve_faults", p).shipped for p in ("p1", "p2", "p3", "p4")}
        assert shipped == {"p1": True, "p2": True, "p3": False, "p4": False}


def test_a_team_whose_end_was_never_seen_needs_both_ends_to_pass():
    log = game_log([NEAR_SERVE, FAR_SERVE])
    blind = compute_stats(log, RUN, ServeView("corners_cut", {}))
    assert stat(blind, "serve_in_pct", "p1").reason == "low_attribution_conf"
    assert stat(blind, "serve_in_pct", "p3").reason == "low_attribution_conf"
    assert stat(compute_stats(log, RUN, ServeView("all_corners", {})), "serve_in_pct", "p1").shipped


def test_a_rally_whose_ends_werent_seen_takes_the_ends_of_the_games_other_rallies():
    log = game_log([NEAR_SERVE, NEAR_SERVE])
    seen = ServeView("corners_cut", {"g1_r2": {"A": "near", "B": "far"}})
    assert stat(compute_stats(log, RUN, seen), "serve_in_pct", "p1").den == 2


def test_a_far_team_that_never_served_gets_the_same_reason_as_one_that_did():
    stats = run("corners_cut", NEAR_SERVE)
    for name in SERVE_STATS:
        assert stat(stats, name, "p3").reason == "low_attribution_conf"
