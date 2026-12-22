"""The stat rows: off by at most 1, mean error, the median-count baseline and coverage.

Gold is a hand-written log saved as the studio saves it, in pixels. The run's stats.json comes
from a second hand-written log, so every expected number can be counted from the rallies.
"""

from collections.abc import Collection
from dataclasses import replace
from typing import Any

import pytest

from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.stats import Stats
from dinkdata.eval.load import VideoInputs
from dinkdata.eval.stats import baseline_notes, beats_baseline, score_stats, unmapped_notes
from dinkdata.stats.compute import compute_stats
from tests.eval.event_logs import camera, edited, eval_set, studio_gold, team_swapped, video
from tests.stats.logs import bounce, game_log, hit, net, rally, stat, unseen_bounce

CAM = camera()
RETURNER = {"p1": "p3", "p2": "p4", "p3": "p1", "p4": "p2"}
FILLER = rally(hit("p1", 1), bounce(5, 8), hit("p3", 2), end="unreturned")
"""A rally that gives nobody an error or a winner."""
NO_MEDIAN = "no other dev recording has a finished game with a gold value for the median"
NET_ERROR_BASELINE = {
    "net_errors_baseline_off_by_1",
    "net_errors_baseline_mean_error",
    "net_errors_beats_baseline",
}


def net_error(player: str) -> dict:
    """The player serves and puts the third shot in the net."""
    other = RETURNER[player]
    return rally(
        hit(player, 1),
        bounce(5, 8),
        hit(other, 2),
        bounce(5, 36),
        hit(player, 3),
        net(),
        server=player,
        receiver=other,
        winner="B" if player in ("p1", "p2") else "A",
        end="net",
    )


def net_errors(p1: int = 0, p2: int = 0, p3: int = 0, p4: int = 0) -> list[dict]:
    """A game's rallies, with this many net errors per player."""
    counts = {"p1": p1, "p2": p2, "p3": p3, "p4": p4}
    return [FILLER, *(net_error(p) for p, n in counts.items() for _ in range(n))]


def serve(x: float, y: float) -> dict:
    """p1 serves from the right to (x, y), and the return isn't seen to land."""
    return rally(hit("p1", 1), bounce(x, y), hit("p3", 2), end="unreturned")


DEEP, MEDIUM, WIDE = serve(5, 3), serve(5, 8), serve(15, 3)
"""Two serves in the diagonal box, 3 and 8 ft from the baseline, and one in the wrong box."""


def scored(
    n: int,
    gold: EventLog,
    run: EventLog | None,
    unshipped: Collection[tuple[str, str]] = (),
    setup: str = "dtl_high",
    unreviewed: Collection[str] = (),
) -> VideoInputs:
    """A video whose run has stats.json. `unshipped` are (player, stat) the run leaves out."""
    stats = None if run is None else without(compute_stats(run, "r_synthetic"), unshipped)
    return video(
        n,
        studio_gold(gold, CAM),
        run,
        None if run is None else CAM,
        setup=setup,
        latest=CAM,
        stats=stats,
        unreviewed=unreviewed,
    )


def without(stats: Stats, unshipped: Collection[tuple[str, str]]) -> Stats:
    left_out = {"shipped": False, "reason": "low_conf"}
    return stats.model_copy(
        update={
            "stats": [
                s.model_copy(update=left_out) if (s.subject, s.stat) in unshipped else s
                for s in stats.stats
            ]
        }
    )


def values(rows, stage: str = "stats") -> dict[tuple[str, str], tuple]:
    return {(r.setup, r.metric): (r.value, r.n) for r in rows if r.stage == stage}


# Off by at most 1, and the mean error


def test_a_count_compares_its_value():
    # p1 is off by 2, p2 by 1, p3 and p4 by 0.
    gold, run = game_log(net_errors(p1=1, p2=1)), game_log(net_errors(p1=3, p2=2))
    got = values(score_stats(eval_set(scored(1, gold, run))))
    for setup in ("all", "dtl_high"):
        assert got[setup, "net_errors_off_by_1"] == (3 / 4, 4)
        assert got[setup, "net_errors_mean_error"] == (3 / 4, 4)


@pytest.mark.parametrize(
    ("run", "share", "error"),
    [
        ([DEEP] * 3, 1, 1),  # 3 of 3: both off by 1.
        ([DEEP] * 2, 0, 2),  # 2 of 2: the same percentage, but both off by 2.
        ([DEEP, DEEP, WIDE, WIDE], 0, 2),  # 2 of 4: the numerator is off by 2.
        ([DEEP] * 4 + [WIDE] * 2, 0, 2),  # 4 of 6: the denominator is off by 2.
    ],
)
def test_a_percentage_compares_numerator_and_denominator(run, share, error):
    got = values(score_stats(eval_set(scored(1, game_log([DEEP] * 4), game_log(run)))))
    assert got["all", "serve_in_pct_off_by_1"] == (share, 1)
    assert got["all", "serve_in_pct_mean_error"] == (error, 1)


@pytest.mark.parametrize(
    ("run", "share", "error"),
    [([DEEP, DEEP, MEDIUM], 1, 1), ([DEEP, MEDIUM, MEDIUM], 0, 2)],
)
def test_a_depth_compares_each_bucket(run, share, error):
    got = values(score_stats(eval_set(scored(1, game_log([DEEP] * 3), game_log(run)))))
    assert got["all", "serve_depth_off_by_1"] == (share, 1)
    assert got["all", "serve_depth_mean_error"] == (error, 1)


def test_the_landing_map_has_coverage_and_nothing_else():
    log = game_log([DEEP])
    rows = score_stats(eval_set(scored(1, log, log)))
    assert not any("landing_map" in r.metric for r in rows if r.stage == "stats")
    # p1 has the only bounce, so nobody else has a map to ship.
    assert values(rows, "coverage")["all", "landing_map"] == (1, 1)


# The baseline


def test_scoring_dev_leaves_the_judged_game_out_of_the_median():
    threes, zeros = game_log(net_errors(3, 3, 3, 3)), game_log(net_errors())
    got = values(score_stats(eval_set(scored(1, threes, threes), scored(2, zeros, zeros))))
    # Each game is judged by the other's median, so both are off by 3.
    assert got["all", "net_errors_baseline_off_by_1"] == (0, 8)
    assert got["all", "net_errors_baseline_mean_error"] == (3, 8)
    assert got["all", "net_errors_off_by_1"] == (1, 8)
    assert got["all", "net_errors_beats_baseline"] == (1, 8)


def test_scoring_dev_leaves_the_whole_recording_out_of_the_median():
    two_games = game_log(net_errors(3, 3, 3, 3), net_errors(3, 3, 3, 3))
    zeros = game_log(net_errors())
    got = values(score_stats(eval_set(scored(1, two_games, two_games), scored(2, zeros, zeros))))
    # The first recording's 8 threes are judged by the second's 0, and the second's 4 zeros by 3.
    assert got["all", "net_errors_baseline_off_by_1"] == (0, 12)
    assert got["all", "net_errors_baseline_mean_error"] == (3, 12)


def test_the_only_dev_recording_has_no_median():
    log = game_log(net_errors(3, 3, 3, 3), net_errors())
    rows = score_stats(eval_set(scored(1, log, log)))
    baseline = [r for r in rows if r.metric in NET_ERROR_BASELINE]
    assert {r.metric for r in baseline} == NET_ERROR_BASELINE
    assert {(r.status, r.value) for r in baseline} == {("not_measured", None)}
    assert all(r.reason is not None and NO_MEDIAN in r.reason for r in baseline)
    assert values(rows)["all", "net_errors_off_by_1"] == (1, 8)


def test_scoring_test_takes_the_median_from_dev_gold_only():
    threes, zeros = game_log(net_errors(3, 3, 3, 3)), game_log(net_errors())
    test = [scored(1, zeros, zeros), scored(2, zeros, zeros)]
    es = replace(eval_set(*test), split="test", baseline_videos=[scored(3, threes, None)])
    got = values(score_stats(es))
    assert got["all", "net_errors_baseline_mean_error"] == (3, 8)
    no_dev = score_stats(replace(es, baseline_videos=[]))
    row = next(r for r in no_dev if r.metric == "net_errors_baseline_off_by_1")
    assert (row.status, row.reason) == ("not_measured", NO_MEDIAN)


def test_a_note_counts_the_dev_games_behind_the_medians():
    one, two = game_log(net_errors()), game_log(net_errors(), net_errors())
    dev = eval_set(scored(1, one, one), scored(2, two, two))
    assert baseline_notes(dev) == [
        "The baseline medians come from 3 dev gold games in 2 recordings. "
        "Each game's median leaves out its own recording."
    ]
    test = replace(dev, split="test", baseline_videos=[scored(3, one, None)])
    assert baseline_notes(test) == [
        "The baseline medians come from 1 dev gold game in 1 recording."
    ]
    assert baseline_notes(eval_set(video(1, studio_gold(one, CAM), one, CAM))) == []


def test_an_even_number_of_counts_takes_the_mean_of_the_middle_two():
    # The dev counts are 1, 1, 3 and 3, so the baseline predicts 2 and is off by 1 everywhere.
    dev, gold = game_log(net_errors(1, 1, 3, 3)), game_log(net_errors(3, 3, 3, 3))
    run = game_log(net_errors(1, 3, 3, 3))
    es = replace(
        eval_set(scored(1, gold, run)), split="test", baseline_videos=[scored(2, dev, None)]
    )
    got = values(score_stats(es))
    assert got["all", "net_errors_baseline_off_by_1"] == (1, 4)
    assert got["all", "net_errors_baseline_mean_error"] == (1, 4)
    # The run's mean error is lower, but its share is only 3 of 4.
    assert got["all", "net_errors_mean_error"] == (1 / 2, 4)
    assert got["all", "net_errors_beats_baseline"] == (0, 4)


def test_the_baseline_is_judged_where_the_run_shipped():
    gold, other = game_log(net_errors(p1=4)), game_log(net_errors())
    es = eval_set(scored(1, gold, gold, {("p1", "net_errors")}), scored(2, other, other))
    got = values(score_stats(es))
    # p1's 4 is the only count the baseline gets wrong, and the run didn't ship it.
    assert got["all", "net_errors_baseline_off_by_1"] == (1, 7)
    assert got["all", "net_errors_baseline_mean_error"] == (0, 7)
    # Both are perfect, so the stat doesn't beat the baseline.
    assert got["all", "net_errors_beats_baseline"] == (0, 7)


def test_a_higher_share_beats_the_baseline_even_with_a_larger_mean_error():
    assert beats_baseline([0, 0, 0, 9], [0, 0, 2, 2])
    assert not beats_baseline([0, 0, 2, 2], [0, 0, 0, 9])


def test_a_tied_share_goes_to_the_lower_mean_error():
    assert beats_baseline([0, 0, 1], [0, 1, 1])
    assert not beats_baseline([0, 1, 1], [0, 0, 1])
    assert not beats_baseline([0, 1], [1, 0])


def test_only_count_stats_have_a_baseline():
    log = game_log([DEEP])
    rows = score_stats(eval_set(scored(1, log, log), scored(2, log, log)))
    assert {r.metric.split("_baseline")[0] for r in rows if "_baseline_" in r.metric} == {
        "net_errors",
        "out_errors",
        "serve_faults",
        "winners",
    }


# Which player-games count


def test_accuracy_leaves_out_what_the_run_didnt_ship_and_coverage_counts_it():
    gold, run = game_log(net_errors(p1=4)), game_log(net_errors())
    rows = score_stats(eval_set(scored(1, gold, run, {("p1", "net_errors")})))
    assert values(rows)["all", "net_errors_off_by_1"] == (1, 3)
    assert values(rows, "coverage")["all", "net_errors"] == (3 / 4, 4)


def test_coverage_is_overall_and_per_setup_and_a_skipped_video_ships_nothing():
    log = game_log(net_errors(p1=1))
    es = eval_set(scored(1, log, log), scored(2, log, None, setup="diagonal"))
    rows = score_stats(es)
    coverage = values(rows, "coverage")
    assert coverage["all", "net_errors"] == (1 / 2, 8)
    assert coverage["dtl_high", "net_errors"] == (1, 4)
    assert coverage["diagonal", "net_errors"] == (0, 4)
    # Only p1 served, so only p1 has a gold percentage.
    assert coverage["all", "serve_in_pct"] == (1 / 2, 2)
    assert values(rows)["all", "net_errors_off_by_1"] == (1, 4)
    skipped = next(r for r in rows if (r.setup, r.metric) == ("diagonal", "net_errors_mean_error"))
    assert (skipped.status, skipped.reason) == (
        "not_measured",
        "diagonal: the run shipped no player-game that gold has",
    )


def test_run_games_outside_gold_games_dont_count_and_games_pair_by_time():
    # Gold labels only the second game of the recording, and calls it g1.
    both = game_log(net_errors(p1=5), net_errors(p2=1))
    second: Any = both.games[1].model_dump(mode="json", by_alias=True) | {"id": "g1"}
    for r in second["rallies"]:
        r["id"] = r["id"].replace("g2", "g1")
    data = both.model_dump(mode="json", by_alias=True) | {"games": [second]}
    rows = score_stats(eval_set(scored(1, EventLog.model_validate(data), both)))
    assert values(rows)["all", "net_errors_mean_error"] == (0, 4)
    assert values(rows, "coverage")["all", "net_errors"] == (1, 4)


def test_a_count_gold_couldnt_judge_has_no_value_however_many_other_rallies_it_judged():
    # p1's last shot won the rally, but nobody saw it land, so p1's winners are unknown. The stat
    # code's confidence stays high, because it takes the share of the game's rallies.
    unseen = rally(hit("p1", 1), bounce(5, 8), hit("p3", 2), hit("p1", 3), unseen_bounce())
    log = game_log([unseen, *[FILLER] * 9])
    assert stat(compute_stats(log, "r_synthetic"), "winners", "p1").shipped
    rows = score_stats(eval_set(scored(1, log, log)))
    assert values(rows, "coverage")["all", "winners"] == (1, 3)


def test_gold_without_any_calibration_keeps_the_stats_that_need_no_position():
    log = game_log([DEEP])
    gold = studio_gold(log, CAM)
    blind = video(1, gold, log, None, stats=compute_stats(log, "r_synthetic"))
    es = eval_set(blind)
    measured = {r.metric for r in score_stats(es) if r.stage == "coverage" and r.status == "ok"}
    assert measured == {"net_errors", "out_errors", "serve_faults"}
    (note,) = unmapped_notes(es)
    assert note.startswith("v_5eed00000000e001 has event gold but no calibration.")
    assert unmapped_notes(eval_set(scored(1, log, log))) == []


def test_no_stats_json_is_not_run_and_no_gold_is_not_measured():
    log = game_log([DEEP])
    rows = score_stats(eval_set(video(1, studio_gold(log, CAM), log, CAM)))
    assert {(r.setup, r.status, r.reason) for r in rows} == {
        ("all", "not_run", "the run has no stats.json")
    }
    measured = score_stats(eval_set(scored(1, log, log), scored(2, log, log)))
    assert [r.metric for r in rows] == [r.metric for r in measured if r.setup == "all"]
    stats = compute_stats(log, "r_synthetic")
    rows = score_stats(eval_set(video(1, None, log, CAM, stats=stats)))
    assert {(r.setup, r.status) for r in rows} == {("all", "not_measured")}


# Unfinished gold games


def test_an_unfinished_game_leaves_the_stat_and_coverage_rows():
    # The run is right about g2, but gold stops after its first rally.
    run = game_log(net_errors(p1=1), net_errors(p1=5))
    unlabelled = [e.id for r in run.games[1].rallies[1:] for e in r.events]
    gold = edited(run, drop=unlabelled)
    rows = score_stats(eval_set(scored(1, gold, run, unreviewed=["g2_r2"])))
    assert values(rows)["all", "net_errors_off_by_1"] == (1, 4)
    assert values(rows)["all", "net_errors_mean_error"] == (0, 4)
    assert values(rows, "coverage")["all", "net_errors"] == (1, 4)


def test_scoring_dev_leaves_unfinished_games_out_of_the_median():
    zeros, threes = net_errors(), net_errors(3, 3, 3, 3)
    judged, other = game_log(zeros), game_log(threes, zeros, zeros)
    third = game_log(zeros)
    es = eval_set(
        scored(1, judged, judged),
        scored(2, other, other, setup="diagonal", unreviewed=["g2_r1", "g3_r1"]),
        scored(3, third, third, setup="diagonal", unreviewed=["g1_r1"]),
    )
    # Only the threes are finished. With the zeros, the median would be 0.
    got = values(score_stats(es))
    assert got["dtl_high", "net_errors_baseline_mean_error"] == (3, 4)
    assert baseline_notes(es) == [
        "The baseline medians come from 2 dev gold games in 2 recordings. "
        "Each game's median leaves out its own recording."
    ]


def test_scoring_test_leaves_unfinished_dev_games_out_of_the_median():
    zeros, threes = net_errors(), net_errors(3, 3, 3, 3)
    judged, dev = game_log(zeros), game_log(threes, zeros, zeros)
    es = replace(
        eval_set(scored(1, judged, judged)),
        split="test",
        baseline_videos=[
            scored(2, dev, None, unreviewed=["g2_r1", "g3_r1"]),
            scored(3, judged, None, unreviewed=["g1_r1"]),
        ],
    )
    assert values(score_stats(es))["all", "net_errors_baseline_mean_error"] == (3, 4)
    assert baseline_notes(es) == ["The baseline medians come from 1 dev gold game in 1 recording."]


def test_no_finished_gold_game_is_not_measured():
    log = game_log([DEEP])
    es = eval_set(scored(1, log, log, unreviewed=["g1_r1"]))
    rows = score_stats(es)
    assert {r.stage for r in rows} == {"stats", "coverage"}
    assert {(r.setup, r.status, r.reason) for r in rows} == {
        ("all", "not_measured", "no full-event gold game is finished")
    }
    assert baseline_notes(es) == []


def test_no_finished_dev_game_gives_no_median():
    log = game_log([DEEP])
    dev = scored(2, log, None, unreviewed=["g1_r1"])
    es = replace(eval_set(scored(1, log, log)), split="test", baseline_videos=[dev])
    row = next(r for r in score_stats(es) if r.metric == "net_errors_beats_baseline")
    assert (row.status, row.reason) == ("not_measured", NO_MEDIAN)


def test_a_video_with_no_finished_game_gets_no_calibration_note():
    log = game_log([DEEP])
    blind = video(1, studio_gold(log, CAM), log, unreviewed=["g1_r1"])
    assert unmapped_notes(replace(eval_set(blind), baseline_videos=[blind])) == []


# One A/B team choice per recording


def test_a_swapped_recordings_stats_go_to_the_same_person():
    # Gold's p1 has 3 net errors and p4 has 2. The run calls them p3 and p2.
    gold = game_log(net_errors(p1=3, p4=2))
    got = values(score_stats(eval_set(scored(1, gold, team_swapped(gold)))))
    assert got[("all", "net_errors_off_by_1")] == (1, 4)
    assert got[("all", "net_errors_mean_error")] == (0, 4)
    assert got[("all", "serve_in_pct_mean_error")] == (0, 2)


def test_a_swapped_recordings_coverage_and_baseline_follow_the_swap():
    # Only gold's p1 serves in, so only the run's p3 has serve stats. The run doesn't ship the
    # net errors of its p3, who is gold's p1.
    gold = game_log(net_errors(p1=3))
    other = scored(2, game_log(net_errors(p1=1, p2=1, p3=1, p4=1)), None)
    swapped = scored(1, gold, team_swapped(gold), unshipped=[("p3", "net_errors")])
    rows = score_stats(eval_set(swapped, other))
    assert values(rows, "coverage")[("all", "serve_depth")] == (pytest.approx(1 / 5), 5)
    # The baseline predicts 1 for the three players the run shipped, who made no net error.
    assert values(rows)[("all", "net_errors_baseline_mean_error")] == (1, 3)
    assert values(rows)[("all", "net_errors_mean_error")] == (0, 3)


def test_a_partner_swap_in_a_swapped_recording_still_counts_against_the_stats():
    # The run also gives p1's 3 net errors to the partner: its p4 stands for gold's p2.
    gold = game_log(net_errors(p1=3))
    run = team_swapped(game_log(net_errors(p2=3)))
    got = values(score_stats(eval_set(scored(1, gold, run))))
    assert got[("all", "net_errors_off_by_1")] == (0.5, 4)
    assert got[("all", "net_errors_mean_error")] == (1.5, 4)


def test_scoring_test_applies_the_swap_and_takes_the_median_from_dev_as_labelled():
    gold = game_log(net_errors(p1=3))
    dev = scored(2, game_log(net_errors(p1=1, p2=1, p3=1, p4=1)), None)
    es = eval_set(scored(1, gold, team_swapped(gold)))
    got = values(score_stats(replace(es, split="test", baseline_videos=[dev])))
    assert got[("all", "net_errors_mean_error")] == (0, 4)
    assert got[("all", "net_errors_baseline_mean_error")] == (pytest.approx(5 / 4), 4)
