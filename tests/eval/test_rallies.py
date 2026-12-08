"""The rally rows and the serve-state rows (docs/EVAL.md, "Rally rows")."""

import pytest

from dinkdata.eval.missed import missed_notes
from dinkdata.eval.rallies import score_rallies, score_serve_states
from tests.eval.rally_logs import at, eval_set, event_log, rally_labels, video

V1, V2 = "v_5eed00000000e001", "v_5eed00000000e002"
RALLY_METRICS = [
    "start_and_end_within_0_5s",
    "missed_rallies",
    "extra_rallies",
    "outside_gold_games",
]
SERVE_METRICS = ["server_accuracy", "side_accuracy", "team_accuracy"]


def table(rows, setup="all"):
    """metric: (value, n) for the `setup` rows."""
    return {r.metric: (r.value, r.n) for r in rows if r.setup == setup}


def scored(*videos):
    es = eval_set(*videos)
    return table(score_rallies(es)) | table(score_serve_states(es))


def test_a_run_that_finds_every_rally_scores_full_marks():
    gold = rally_labels(V1, [at(10, 18), at(20, 28, "p3", "left")])
    run = event_log(V1, [at(10.2, 18.1), at(20.3, 27.8, "p3", "left")])
    assert scored(video(1, run=run, rallies=gold)) == {
        "start_and_end_within_0_5s": (1, 2),
        "missed_rallies": (0, 2),
        "extra_rallies": (0, 2),
        "outside_gold_games": (0, 1),
        "server_accuracy": (1, 2),
        "side_accuracy": (1, 2),
        "team_accuracy": (1, 2),
    }


def test_a_rally_whose_end_is_off_is_both_missed_and_extra():
    gold = rally_labels(V1, [at(10, 18), at(20, 28)])
    run = event_log(V1, [at(10, 18), at(20, 29)])
    got = scored(video(1, run=run, rallies=gold))
    assert got["start_and_end_within_0_5s"] == (0.5, 2)
    assert got["missed_rallies"] == (1, 2)
    assert got["extra_rallies"] == (1, 2)
    assert got["server_accuracy"] == (1, 1)


def test_a_run_rally_outside_every_gold_game_is_counted_apart_never_as_extra():
    gold = rally_labels(V1, [at(10, 18), at(20, 28)])
    run = event_log(V1, [at(10, 18), at(20, 28)], [at(40, 48), at(50, 58)])
    got = scored(video(1, run=run, rallies=gold))
    assert got["extra_rallies"] == (0, 2)
    assert got["outside_gold_games"] == (2, 1)


def test_server_side_and_team_are_judged_over_matched_rallies():
    gold = rally_labels(
        V1, [at(10, 18, "p1", "right"), at(20, 28, "p1", "left"), at(30, 38, "p3", "right")]
    )
    # The partner serves, then the wrong side, then the other team.
    run = event_log(
        V1,
        [
            at(10, 18, "p2", "right"),
            at(20, 28, "p1", "right"),
            at(30, 38, "p1", "right"),
            at(60, 61),
        ],
    )
    got = scored(video(1, run=run, rallies=gold))
    assert got["server_accuracy"] == (pytest.approx(1 / 3), 3)
    assert got["side_accuracy"] == (pytest.approx(2 / 3), 3)
    assert got["team_accuracy"] == (pytest.approx(2 / 3), 3)


def test_rows_are_given_per_setup_with_intervals_over_games():
    gold = rally_labels(V1, [at(10, 18), at(20, 28)])
    perfect = video(1, run=event_log(V1, [at(10, 18), at(20, 28)]), rallies=gold)
    half = video(2, run=event_log(V2, [at(10, 18)]), rallies=gold, setup="diagonal")
    rows = score_rallies(eval_set(perfect, half))
    within = {r.setup: (r.value, r.lo, r.hi, r.n) for r in rows if r.metric == RALLY_METRICS[0]}
    assert within == {
        "all": (0.75, 0.5, 1, 4),
        "dtl_low": (1, 1, 1, 2),
        "diagonal": (0.5, 0.5, 0.5, 2),
    }
    missed = {r.setup: (r.value, r.lo, r.hi) for r in rows if r.metric == "missed_rallies"}
    assert missed == {"all": (1, 0, 2), "dtl_low": (0, 0, 0), "diagonal": (1, 1, 1)}


def test_a_gold_video_the_run_skipped_is_all_missed_and_left_out_of_matched_rows():
    gold = rally_labels(V1, [at(10, 18), at(20, 28)])
    found = video(1, run=event_log(V1, [at(10, 18), at(20, 28)]), rallies=gold)
    skipped = video(2, rallies=rally_labels(V2, [at(10, 18), at(20, 28)]))
    es = eval_set(found, skipped)
    got = table(score_rallies(es)) | table(score_serve_states(es))
    assert got["start_and_end_within_0_5s"] == (0.5, 4)
    assert got["missed_rallies"] == (2, 4)
    assert got["outside_gold_games"] == (0, 1)
    assert got["server_accuracy"] == (1, 2)
    assert missed_notes(es) == [
        f"{V2} has rally gold but no events.json in the run. It counts as all missed."
    ]


def test_with_no_events_json_on_any_video_every_row_is_not_run():
    es = eval_set(video(1, rallies=rally_labels(V1, [at(10, 18)])))
    rows = score_rallies(es) + score_serve_states(es)
    assert [(r.metric, r.status, r.reason) for r in rows] == [
        (m, "not_run", "the run has no events.json") for m in RALLY_METRICS + SERVE_METRICS
    ]


def test_with_no_rally_or_event_gold_every_row_is_not_measured():
    es = eval_set(video(1, run=event_log(V1, [at(10, 18)])))
    rows = score_rallies(es) + score_serve_states(es)
    assert {(r.status, r.reason) for r in rows} == {
        ("not_measured", "no video has rally gold or full-event gold")
    }
    assert [r.metric for r in rows] == RALLY_METRICS + SERVE_METRICS


def test_full_event_gold_replaces_the_rally_gold_of_the_same_game():
    # The rally gold start is 0.6 s off the event gold start, which has exact frames.
    events = event_log(V1, [at(10, 18)])
    rallies = rally_labels(V1, [at(10.6, 18)], [at(50, 58, "p3")])
    run = event_log(V1, [at(10, 18)], [at(50, 58, "p4")])
    got = scored(video(1, run=run, events=events, rallies=rallies))
    assert got["start_and_end_within_0_5s"] == (1, 2)
    assert got["extra_rallies"] == (0, 2)
    assert got["server_accuracy"] == (0.5, 2)


def test_full_event_gold_alone_scores_the_rallies():
    events = event_log(V1, [at(10, 18), at(20, 28)])
    run = event_log(V1, [at(10.1, 18.1)])
    got = scored(video(1, run=run, events=events))
    assert got["start_and_end_within_0_5s"] == (0.5, 2)
    assert got["missed_rallies"] == (1, 2)
