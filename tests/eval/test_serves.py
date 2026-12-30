"""The serve-detection rows (docs/EVAL.md, "Serve-detection rows")."""

import pytest

from dinkdata.eval.score import METRICS, score
from dinkdata.eval.serves import score_serves
from tests.eval.rally_logs import at, eval_set, event_log, rally_labels, video

V1, V2 = "v_5eed00000000e001", "v_5eed00000000e002"
FOUND, CORRECT, FOUND_CLOSE = NAMES = [
    "serves_found_within_3s",
    "serves_correct_within_3s",
    "serves_found_within_0_5s",
]


def table(rows, setup="all"):
    """metric: (value, n) for the `setup` rows."""
    return {r.metric: (r.value, r.n) for r in rows if r.setup == setup}


def scored(*videos):
    return table(score_serves(eval_set(*videos)))


def test_a_run_that_finds_every_serve_scores_full_marks_whatever_the_rally_ends():
    gold = rally_labels(V1, [at(10, 18), at(30, 38)])
    run = event_log(V1, [at(10.2, 28), at(29.8, 31)])
    assert scored(video(1, run=run, rallies=gold)) == {
        FOUND: (1, 2),
        CORRECT: (1, 2),
        FOUND_CLOSE: (1, 2),
    }


def test_a_missed_serve_lowers_found_and_not_correct():
    gold = rally_labels(V1, [at(10, 18), at(30, 38)])
    run = event_log(V1, [at(10, 18)])
    assert scored(video(1, run=run, rallies=gold)) == {
        FOUND: (0.5, 2),
        CORRECT: (1, 1),
        FOUND_CLOSE: (0.5, 2),
    }


def test_a_false_serve_inside_a_gold_game_lowers_correct_and_not_found():
    gold = rally_labels(V1, [at(10, 18), at(30, 38)])
    run = event_log(V1, [at(10, 18), at(22, 24), at(30, 38)])
    assert scored(video(1, run=run, rallies=gold)) == {
        FOUND: (1, 2),
        CORRECT: (pytest.approx(2 / 3), 3),
        FOUND_CLOSE: (1, 2),
    }


def test_of_two_detected_serves_near_one_gold_serve_only_one_pairs():
    gold = rally_labels(V1, [at(10, 18)])
    run = event_log(V1, [at(9, 9.5), at(10.2, 18)])
    assert scored(video(1, run=run, rallies=gold)) == {
        FOUND: (1, 1),
        CORRECT: (0.5, 2),
        FOUND_CLOSE: (1, 1),
    }


def test_a_serve_3_s_off_is_found_and_one_further_off_is_missed_and_false():
    gold = rally_labels(V1, [at(10, 18), at(30, 38)])
    run = event_log(V1, [at(13, 18), at(33.1, 38)])
    assert scored(video(1, run=run, rallies=gold)) == {
        FOUND: (0.5, 2),
        CORRECT: (0.5, 2),
        FOUND_CLOSE: (0, 2),
    }


def test_the_half_second_row_pairs_again_instead_of_filtering_the_3_s_pairs():
    # Within 3 s the most pairs are 10 with 7.5 and 12 with 10.1, both over 0.5 s off. Within
    # 0.5 s the serve at 10.1 pairs with the one at 10.
    gold = rally_labels(V1, [at(10, 11), at(12, 18)])
    run = event_log(V1, [at(7.5, 8), at(10.1, 18)])
    assert scored(video(1, run=run, rallies=gold)) == {
        FOUND: (1, 2),
        CORRECT: (1, 2),
        FOUND_CLOSE: (0.5, 2),
    }


def test_serves_outside_every_gold_game_are_left_out():
    gold = rally_labels(V1, [at(10, 18)])
    run = event_log(V1, [at(10, 18)], [at(40, 48), at(50, 58)])
    assert scored(video(1, run=run, rallies=gold))[CORRECT] == (1, 1)


def test_a_serve_just_before_the_gold_game_still_pairs():
    # The gold game spans 9 to 19 s. Pairing comes before the game limit.
    gold = rally_labels(V1, [at(10, 18)])
    run = event_log(V1, [at(8, 18)])
    got = scored(video(1, run=run, rallies=gold))
    assert (got[FOUND], got[CORRECT]) == ((1, 1), (1, 1))


@pytest.mark.parametrize("end", [36.5, 60.0])
def test_an_unpaired_serve_is_in_a_game_by_its_start_whatever_its_rally_end(end):
    # The gold game spans 9 to 39 s. A rally from 36 to 60 s has its middle outside the game.
    gold = rally_labels(V1, [at(10, 18), at(30, 38)])
    run = event_log(V1, [at(10, 18), at(30, 32), at(36, end)])
    assert scored(video(1, run=run, rallies=gold))[CORRECT] == (pytest.approx(2 / 3), 3)


def test_an_unpaired_serve_before_the_gold_game_is_out_though_its_rally_reaches_into_it():
    # The gold game spans 19 to 39 s, and the middle of the rally from 5 to 35 s is inside it.
    gold = rally_labels(V1, [at(20, 28), at(36, 38)])
    run = event_log(V1, [at(5, 35), at(36, 38)])
    assert scored(video(1, run=run, rallies=gold))[CORRECT] == (1, 1)


def test_a_false_serve_where_two_gold_games_touch_counts_once():
    # The gold games span 9 to 19 s and 19 to 29 s. The serve at 20.2 s is nearer to gold's at 20 s,
    # so the one at 19 s is false.
    gold = rally_labels(V1, [at(10, 18)], [at(20, 28)])
    run = event_log(V1, [at(10, 18), at(19, 19.5), at(20.2, 28)])
    assert scored(video(1, run=run, rallies=gold)) == {
        FOUND: (1, 2),
        CORRECT: (pytest.approx(2 / 3), 3),
        FOUND_CLOSE: (1, 2),
    }


def test_a_gold_video_the_run_skipped_is_all_missed_and_left_out_of_correct():
    gold = [at(10, 18), at(30, 38)]
    found = video(1, run=event_log(V1, gold), rallies=rally_labels(V1, gold))
    skipped = video(2, rallies=rally_labels(V2, gold), setup="diagonal")
    rows = score_serves(eval_set(found, skipped))
    assert table(rows) == {FOUND: (0.5, 4), CORRECT: (1, 2), FOUND_CLOSE: (0.5, 4)}
    diagonal = [(r.metric, r.status, r.value, r.reason) for r in rows if r.setup == "diagonal"]
    assert diagonal == [
        (FOUND, "ok", 0, None),
        (CORRECT, "not_measured", None, "diagonal: the run has no serves in gold games"),
        (FOUND_CLOSE, "ok", 0, None),
    ]


def test_a_game_where_the_run_found_no_serve_is_all_missed_and_left_out_of_correct():
    gold = rally_labels(V1, [at(10, 18)], [at(50, 58)])
    run = event_log(V1, [at(10, 18)])
    assert scored(video(1, run=run, rallies=gold)) == {
        FOUND: (0.5, 2),
        CORRECT: (1, 1),
        FOUND_CLOSE: (0.5, 2),
    }


def test_rows_are_given_per_setup_with_intervals_over_games():
    gold = [at(10, 18), at(30, 38)]
    perfect = video(1, run=event_log(V1, gold), rallies=rally_labels(V1, gold))
    half = video(
        2, run=event_log(V2, [at(10, 18)]), rallies=rally_labels(V2, gold), setup="diagonal"
    )
    rows = score_serves(eval_set(perfect, half))
    assert {r.setup: (r.value, r.lo, r.hi, r.n) for r in rows if r.metric == FOUND} == {
        "all": (0.75, 0.5, 1, 4),
        "dtl_low": (1, 1, 1, 2),
        "diagonal": (0.5, 0.5, 0.5, 2),
    }


def test_full_event_gold_replaces_the_rally_gold_of_the_same_game():
    events = event_log(V1, [at(10, 18)])
    rallies = rally_labels(V1, [at(10.6, 18)], [at(50, 58)])
    run = event_log(V1, [at(10, 18)], [at(50, 58)])
    got = scored(video(1, run=run, events=events, rallies=rallies))
    assert got == {FOUND: (1, 2), CORRECT: (1, 2), FOUND_CLOSE: (1, 2)}


def test_serves_inside_an_unfinished_event_game_without_rally_gold_count_nowhere():
    events = event_log(V1, [at(10, 18)], [at(50, 58)])
    games = list(events.games)
    waiting = [r.model_copy(update={"reviewed": False}) for r in games[1].rallies]
    games[1] = games[1].model_copy(update={"rallies": waiting})
    events = events.model_copy(update={"games": games})
    run = event_log(V1, [at(10, 18)], [at(50, 58)])
    got = scored(video(1, run=run, events=events))
    assert got == {FOUND: (1, 1), CORRECT: (1, 1), FOUND_CLOSE: (1, 1)}


def test_with_no_events_json_every_row_is_not_run_and_with_no_gold_not_measured():
    no_run = score_serves(eval_set(video(1, rallies=rally_labels(V1, [at(10, 18)]))))
    assert [(r.stage, r.metric, r.status, r.reason) for r in no_run] == [
        ("serve_states", m, "not_run", "the run has no events.json") for m in NAMES
    ]
    no_gold = score_serves(eval_set(video(1, run=event_log(V1, [at(10, 18)]))))
    assert [(r.metric, r.status, r.reason) for r in no_gold] == [
        (m, "not_measured", "no video has rally gold or full-event gold") for m in NAMES
    ]


def test_the_rows_the_m3_rally_goal_reads_are_better_when_higher():
    directions = {m.name: m.better for m in METRICS if m.stage == "serve_states"}
    assert [directions[name] for name in NAMES] == ["higher", "higher", "information"]


def test_the_rows_come_last_in_the_serve_states_stage_of_the_eval_table():
    gold = [at(10, 18)]
    rows = score(eval_set(video(1, run=event_log(V1, gold), rallies=rally_labels(V1, gold))))
    stage = [r.metric for r in rows if r.stage == "serve_states" and r.setup == "all"]
    assert stage[-3:] == NAMES
