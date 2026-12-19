"""The game-boundary rows (docs/EVAL.md, "Game-boundary rows")."""

from dinkdata.eval.games import score_games
from tests.eval.rally_logs import at, eval_set, event_log, rally_labels, video

V1 = "v_5eed00000000e001"
METRICS = ["boundaries_right", "missed_games", "extra_games"]

GOLD = rally_labels(
    V1,
    [at(10, 18), at(20, 28), at(30, 38)],
    [at(110, 118), at(120, 128), at(130, 138)],
)
"""Two gold games, three rallies each."""


def table(rows, setup="all"):
    return {
        r.metric: (r.value, r.n) if r.status == "ok" else r.reason for r in rows if r.setup == setup
    }


def scored(*games):
    run = event_log(V1, *games)
    return table(score_games(eval_set(video(1, run=run, rallies=GOLD))))


def test_games_found_with_the_same_first_serve_and_last_rally_are_right():
    got = scored(
        [at(10, 18), at(20, 28), at(30, 38)],
        [at(110, 118), at(120, 128), at(130, 138)],
    )
    assert got == {"boundaries_right": (1, 2), "missed_games": (0, 2), "extra_games": (0, 2)}


def test_the_first_serve_may_be_up_to_3_s_from_golds_and_rallies_need_not_pair():
    """Rally ends are often late (K8), so the row reads only the serves."""
    got = scored(
        [at(13, 19), at(20.5, 29), at(32.9, 50)],
        [at(107, 118), at(120, 128), at(131, 160)],
    )
    assert got["boundaries_right"] == (1, 2)


def test_a_first_serve_more_than_3_s_from_golds_is_wrong():
    got = scored(
        [at(13.5, 18), at(20, 28), at(30, 38)],
        [at(110, 118), at(120, 128), at(130, 138)],
    )
    assert got["boundaries_right"] == (0.5, 2)


def test_a_game_that_stops_a_rally_early_or_runs_a_rally_late_is_wrong():
    """The first run game ends one rally early. The second takes in a serve after gold's end."""
    got = scored(
        [at(10, 18), at(20, 28)],
        [at(110, 118), at(120, 128), at(130, 138), at(150, 158)],
    )
    assert got["boundaries_right"] == (0, 2)
    assert got["missed_games"] == (0, 2)


def test_a_gold_game_split_in_two_is_wrong_with_one_extra_game():
    """Games pair one to one by the largest overlap, so the smaller half is extra."""
    got = scored(
        [at(10, 18), at(20, 28), at(30, 38)],
        [at(110, 118)],
        [at(120, 128), at(130, 138)],
    )
    assert got == {"boundaries_right": (0.5, 2), "missed_games": (0, 2), "extra_games": (1, 2)}


def test_two_gold_games_run_together_are_one_right_at_most_and_one_missed():
    got = scored([at(10, 18), at(20, 28), at(30, 38), at(110, 118), at(120, 128), at(130, 138)])
    assert got == {"boundaries_right": (0, 2), "missed_games": (1, 2), "extra_games": (0, 2)}


def test_a_run_game_outside_every_gold_game_is_not_extra():
    """Gold may cover only some games of a recording, so a run game it doesn't cover isn't
    judged. #190 counts these on recordings gold covers fully."""
    got = scored(
        [at(10, 18), at(20, 28), at(30, 38)],
        [at(110, 118), at(120, 128), at(130, 138)],
        [at(400, 408), at(420, 428)],
    )
    assert got["extra_games"] == (0, 2)


def test_a_gold_video_the_run_skipped_misses_every_game():
    found = video(1, run=event_log(V1, [at(10, 18), at(20, 28), at(30, 38)]), rallies=GOLD)
    skipped = video(2, rallies=GOLD, setup="diagonal")
    rows = score_games(eval_set(found, skipped))
    assert table(rows)["missed_games"] == (3, 4)
    assert table(rows, "diagonal") == {
        "boundaries_right": (0, 2),
        "missed_games": (2, 2),
        "extra_games": (0, 2),
    }


def test_rows_are_given_per_setup_with_intervals_over_games():
    right = video(
        1,
        run=event_log(V1, [at(10, 18), at(20, 28), at(30, 38)], [at(110, 118), at(120, 128)]),
        rallies=GOLD,
    )
    rows = score_games(eval_set(right))
    got = {r.setup: (r.value, r.lo, r.hi, r.n) for r in rows if r.metric == "boundaries_right"}
    assert got == {"all": (0.5, 0, 1, 2), "dtl_low": (0.5, 0, 1, 2)}


def test_with_no_events_json_on_any_video_every_row_is_not_run():
    rows = score_games(eval_set(video(1, rallies=GOLD)))
    assert [(r.metric, r.status, r.reason) for r in rows] == [
        (m, "not_run", "the run has no events.json") for m in METRICS
    ]


def test_with_no_rally_or_event_gold_every_row_is_not_measured():
    rows = score_games(eval_set(video(1, run=event_log(V1, [at(10, 18)]))))
    assert [(r.metric, r.status, r.reason) for r in rows] == [
        (m, "not_measured", "no video has rally gold or full-event gold") for m in METRICS
    ]
