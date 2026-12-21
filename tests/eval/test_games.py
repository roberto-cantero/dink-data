"""The game-boundary rows (docs/EVAL.md, "Game-boundary rows")."""

from dinkdata.eval.games import game_notes, score_games, uncovered_s
from tests.eval.rally_logs import at, eval_set, event_log, rally_labels, video

V1 = "v_5eed00000000e001"
METRICS = ["boundaries_right", "missed_games", "extra_games"]

GOLD = rally_labels(
    V1,
    [at(10, 18), at(20, 28), at(30, 38)],
    [at(110, 118), at(120, 128), at(130, 138)],
)
"""Two gold games, three rallies each. Gold spans 9 s to 39 s and 109 s to 139 s."""
COVERED_S = 300.0
"""A recording length that leaves at most 161 s without gold, so gold covers every game."""


def table(rows, setup="all"):
    return {
        r.metric: (r.value, r.n) if r.status == "ok" else r.reason for r in rows if r.setup == setup
    }


def scored(*games, duration_s=COVERED_S):
    run = event_log(V1, *games)
    return table(score_games(eval_set(video(1, run=run, rallies=GOLD, duration_s=duration_s))))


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


def test_on_a_fully_covered_recording_a_run_game_outside_every_gold_game_is_extra():
    got = scored(
        [at(10, 18), at(20, 28), at(30, 38)],
        [at(110, 118), at(120, 128), at(130, 138)],
        [at(200, 208), at(220, 228)],
    )
    assert got["extra_games"] == (1, 2)


def test_a_recording_with_more_than_3_minutes_without_gold_has_no_extra_games_row():
    """Gold may have skipped a real game in the uncovered part, so extra games aren't judged.
    The other rows still count its games."""
    got = scored(
        [at(10, 18), at(20, 28), at(30, 38)],
        [at(110, 118), at(120, 128), at(130, 138)],
        [at(400, 408), at(420, 428)],
        duration_s=600.0,
    )
    assert got == {
        "boundaries_right": (1, 2),
        "missed_games": (0, 2),
        "extra_games": "no recording has gold over every game",
    }


def test_the_uncovered_time_is_the_longest_stretch_without_gold():
    def gap(duration_s):
        return uncovered_s(video(1, rallies=GOLD, duration_s=duration_s))

    assert gap(150.0) == 70.0
    assert gap(319.0) == 180.0
    assert gap(None) is None
    late_start = rally_labels(V1, [at(200, 208)])
    assert uncovered_s(video(1, rallies=late_start, duration_s=250.0)) == 199.0


def test_exactly_3_minutes_without_gold_is_still_fully_covered():
    got = scored([at(10, 18), at(20, 28), at(30, 38)], [at(200, 208)], duration_s=319.0)
    assert got["extra_games"] == (1, 2)


def test_the_notes_list_the_recordings_left_out_of_the_extra_games_row():
    run = event_log(V1, [at(10, 18)])
    covered = video(1, run=run, rallies=GOLD, duration_s=COVERED_S)
    long = video(2, run=run, rallies=GOLD, duration_s=600.0)
    unknown = video(3, run=run, rallies=GOLD)
    assert game_notes(eval_set(covered, long, unknown)) == [
        "v_5eed00000000e002: the extra-game row leaves it out, because gold leaves 8 minutes "
        "uncovered.",
        "v_5eed00000000e003: the extra-game row leaves it out, because the catalog has no length "
        "for it.",
    ]


def test_a_gold_video_the_run_skipped_misses_every_game():
    run = event_log(V1, [at(10, 18), at(20, 28), at(30, 38)])
    found = video(1, run=run, rallies=GOLD, duration_s=COVERED_S)
    skipped = video(2, rallies=GOLD, setup="diagonal", duration_s=COVERED_S)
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
        duration_s=COVERED_S,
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
