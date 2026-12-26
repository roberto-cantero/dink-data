"""The rally rows and the serve-state rows (docs/EVAL.md, "Rally rows")."""

import pytest

from dinkdata.eval.missed import missed_notes
from dinkdata.eval.rallies import (
    rally_games,
    score_rallies,
    score_serve_states,
    swap_notes,
    team_choices,
    unfinished_notes,
)
from tests.eval.rally_logs import at, eval_set, event_log, rally_labels, video

V1, V2 = "v_5eed00000000e001", "v_5eed00000000e002"
RALLY_METRICS = [
    "start_and_end_within_0_5s",
    "missed_rallies",
    "extra_rallies",
    "outside_gold_games",
]
SERVE_METRICS = ["server_accuracy", "side_accuracy", "team_accuracy", "swapped_recordings"]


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
        "swapped_recordings": (0, 1),
    }


def test_a_rally_whose_end_is_off_is_both_missed_and_extra():
    gold = rally_labels(V1, [at(10, 18), at(20, 28)])
    run = event_log(V1, [at(10, 18), at(20, 29)])
    got = scored(video(1, run=run, rallies=gold))
    assert got["start_and_end_within_0_5s"] == (0.5, 2)
    assert got["missed_rallies"] == (1, 2)
    assert got["extra_rallies"] == (1, 2)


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


def unfinished(log, game):
    """`log` with every rally of game number `game` unreviewed."""
    games = list(log.games)
    rallies = [r.model_copy(update={"reviewed": False}) for r in games[game - 1].rallies]
    games[game - 1] = games[game - 1].model_copy(update={"rallies": rallies})
    return log.model_copy(update={"games": games})


def test_an_unfinished_event_game_gives_way_to_its_rally_gold():
    # The same game as above, but the event gold isn't finished, so the rally gold's late start
    # decides.
    events = unfinished(event_log(V1, [at(10, 18)]), 1)
    rallies = rally_labels(V1, [at(10.6, 18)])
    run = event_log(V1, [at(10, 18)])
    got = scored(video(1, run=run, events=events, rallies=rallies))
    assert got["start_and_end_within_0_5s"] == (0, 1)
    assert got["extra_rallies"] == (1, 1)


def test_an_unfinished_event_game_without_rally_gold_is_left_out_with_its_run_rallies():
    events = unfinished(event_log(V1, [at(10, 18)], [at(50, 58)]), 2)
    run = event_log(V1, [at(10, 18)], [at(50, 58), at(58.2, 58.6)])
    got = scored(video(1, run=run, events=events))
    assert got["start_and_end_within_0_5s"] == (1, 1)
    assert got["extra_rallies"] == (0, 1)
    assert got["outside_gold_games"] == (0, 1)


def test_rallies_with_the_same_id_in_event_and_rally_gold_stay_in_their_own_game():
    events = event_log(V1, [at(10, 18)])
    rallies = rally_labels(V1, [at(100, 108, "p3")])
    run = event_log(V1, [at(10, 18)], [at(100, 108, "p4")])
    games = rally_games(eval_set(video(1, run=run, events=events, rallies=rallies)))
    assert [(g.source, [(a.id, b.id) for a, b in g.rally_pairs]) for g in games] == [
        ("gold-events", [("g1_r1", "g1_r1")]),
        ("gold-rallies", [("g1_r1", "g2_r1")]),
    ]
    assert [g.serve_pairs for g in games] == [g.rally_pairs for g in games]
    got = scored(video(1, run=run, events=events, rallies=rallies))
    assert got["server_accuracy"] == (0.5, 2)


def test_with_only_unfinished_event_gold_every_row_is_not_measured():
    es = eval_set(
        video(
            1, run=event_log(V1, [at(10, 18)]), events=event_log(V1, [at(10, 18)], reviewed=False)
        )
    )
    rows = score_rallies(es) + score_serve_states(es)
    assert {(r.status, r.reason) for r in rows} == {
        ("not_measured", "no video has rally gold or a finished full-event gold game")
    }


def test_the_notes_say_what_the_rally_rows_do_with_an_unfinished_game():
    events = unfinished(unfinished(event_log(V1, [at(10, 18)], [at(50, 58)]), 1), 2)
    rallies = rally_labels(V1, [at(10, 18)])
    es = eval_set(video(1, run=event_log(V1, [at(10, 18)]), events=events, rallies=rallies))
    assert unfinished_notes(es) == [
        f"{V1} g1: the rally, serve-state and rally-winner rows use its rally gold instead.",
        f"{V1} g2 has no rally gold either, so the rally, serve-state and rally-winner rows "
        "leave it out too.",
    ]


def test_a_run_rally_in_the_part_of_a_rally_gold_game_that_event_gold_left_uncovered_is_outside():
    events = event_log(V1, [at(10, 18)])
    rallies = rally_labels(V1, [at(10, 18), at(20, 28)])
    run = event_log(V1, [at(10, 18), at(24, 25)])
    got = scored(video(1, run=run, events=events, rallies=rallies))
    assert got["extra_rallies"] == (0, 1)
    assert got["outside_gold_games"] == (1, 1)


# The serve-state rows pair rallies by serve time within 3 s, and the rally rows don't


def test_a_late_gold_start_leaves_the_rally_missed_but_its_server_judged():
    # Gold starts 0.9 s after the hit, which the run times right.
    gold = rally_labels(V1, [at(10.9, 18), at(20.9, 28, "p3", "left")])
    run = event_log(V1, [at(10, 18), at(20, 28, "p4", "left")])
    got = scored(video(1, run=run, rallies=gold))
    assert got["start_and_end_within_0_5s"] == (0, 2)
    assert got["missed_rallies"] == (2, 2)
    assert got["extra_rallies"] == (2, 2)
    assert got["server_accuracy"] == (0.5, 2)
    assert got["side_accuracy"] == (1, 2)
    assert got["team_accuracy"] == (1, 2)


def test_a_late_rally_end_doesnt_take_the_rally_out_of_the_serve_rows():
    gold = rally_labels(V1, [at(10, 14), at(30, 34)])
    run = event_log(V1, [at(10, 29), at(30, 34)])
    got = scored(video(1, run=run, rallies=gold))
    assert got["start_and_end_within_0_5s"] == (0.5, 2)
    assert got["server_accuracy"] == (1, 2)


@pytest.mark.parametrize(("start", "judged"), [(13.0, 2), (13.1, 1), (7.0, 2), (6.9, 1)])
def test_a_serve_more_than_3_s_away_isnt_judged(start, judged):
    gold = rally_labels(V1, [at(10, 18), at(30, 38)])
    run = event_log(V1, [at(start, 18), at(30, 38)])
    assert scored(video(1, run=run, rallies=gold))["server_accuracy"] == (1, judged)


def test_an_extra_serve_near_a_real_one_isnt_judged():
    # The run has a false serve by p3 at 8 s. The real serve at 10 s is nearer to gold.
    gold = rally_labels(V1, [at(10.4, 18), at(30, 38)])
    run = event_log(V1, [at(8, 9.8, "p3"), at(10, 18), at(30, 38)])
    got = scored(video(1, run=run, rallies=gold))
    assert got["server_accuracy"] == (1, 2)
    assert got["team_accuracy"] == (1, 2)


def test_the_team_choice_reads_the_rallies_paired_by_serve():
    # The run swaps the teams, and only the first rally has its end within 0.5 s.
    gold = rally_labels(V1, [at(10, 18, "p1"), at(20, 28, "p2"), at(30, 38, "p3")])
    run = event_log(V1, [at(10, 18, "p1"), at(20, 29, "p4"), at(30, 39, "p1")])
    es = eval_set(video(1, run=run, rallies=gold))
    choice = team_choices(es)["v_5eed00000000e001"]
    assert (choice.matched_rallies, choice.agree_swapped, choice.swapped) == (3, 2, True)
    assert table(score_serve_states(es))["server_accuracy"] == (pytest.approx(2 / 3), 3)


# One A/B team choice per recording


def serves(*servers: str) -> list:
    """Rallies 10 s apart, one for each server."""
    return [at(10 * n, 10 * n + 8, server) for n, server in enumerate(servers, start=1)]


def serve_rows(gold: list, run: list) -> dict:
    """The serve-state rows of one recording, from its gold and run servers in time order."""
    es = eval_set(
        video(1, run=event_log(V1, serves(*run)), rallies=rally_labels(V1, serves(*gold)))
    )
    return table(score_serve_states(es))


def test_a_recording_whose_teams_are_all_swapped_is_scored_with_the_swap():
    # The run calls gold's p1 and p2 its p3 and p4, for the whole recording.
    got = serve_rows(["p1", "p2", "p3", "p4"], ["p3", "p4", "p1", "p2"])
    assert got["team_accuracy"] == (1, 4)
    assert got["server_accuracy"] == (1, 4)
    assert got["swapped_recordings"] == (1, 1)


def test_a_recording_with_the_right_team_names_keeps_them():
    got = serve_rows(["p1", "p2", "p3"], ["p1", "p2", "p3"])
    assert got["team_accuracy"] == (1, 3)
    assert got["server_accuracy"] == (1, 3)
    assert got["swapped_recordings"] == (0, 1)


def test_a_tie_keeps_the_teams_as_named():
    # As named, the first serve is right. Swapped, the second would be.
    got = serve_rows(["p1", "p2"], ["p1", "p4"])
    assert got["team_accuracy"] == (0.5, 2)
    assert got["server_accuracy"] == (0.5, 2)
    assert got["swapped_recordings"] == (0, 1)


@pytest.mark.parametrize(
    ("run", "swapped"),
    [(["p1", "p2", "p3", "p3", "p4"], 0), (["p3", "p4", "p1", "p1", "p2"], 1)],
)
def test_a_team_flip_partway_through_a_recording_still_counts_wrong(run, swapped):
    # The names flip after the third serve, so one choice can only fix one side of the flip.
    got = serve_rows(["p1", "p2", "p3", "p1", "p2"], run)
    assert got["team_accuracy"] == (pytest.approx(3 / 5), 5)
    assert got["server_accuracy"] == (pytest.approx(3 / 5), 5)
    assert got["swapped_recordings"] == (swapped, 1)


def test_a_flip_between_two_games_still_counts_wrong_because_the_choice_is_per_recording():
    gold = rally_labels(V1, [at(10, 18), at(20, 28), at(30, 38)], [at(50, 58), at(60, 68)])
    run = event_log(V1, [at(10, 18), at(20, 28), at(30, 38)], [at(50, 58, "p3"), at(60, 68, "p3")])
    got = scored(video(1, run=run, rallies=gold))
    assert got["team_accuracy"] == (pytest.approx(3 / 5), 5)
    assert got["swapped_recordings"] == (0, 1)


@pytest.mark.parametrize(("run", "swapped"), [(["p2", "p1", "p3"], 0), (["p4", "p3", "p1"], 1)])
def test_a_partner_swap_still_counts_wrong_in_server_accuracy(run, swapped):
    # The run mixes up gold's p1 and p2, in a recording as named and in a swapped one.
    got = serve_rows(["p1", "p2", "p3"], run)
    assert got["team_accuracy"] == (1, 3)
    assert got["server_accuracy"] == (pytest.approx(1 / 3), 3)
    assert got["swapped_recordings"] == (swapped, 1)


def test_each_recording_makes_its_own_choice_and_one_with_no_matched_rally_makes_none():
    def recording(n: int, run: list[str], start: float = 0, setup: str = "dtl_low"):
        moved = [(a + start, b + start, p, s) for a, b, p, s in serves(*run)]
        gold = rally_labels(V1, serves("p1", "p1"))
        return video(n, run=event_log(V1, moved), rallies=gold, setup=setup)

    rows = score_serve_states(
        eval_set(
            recording(1, ["p1", "p1"]),
            recording(2, ["p3", "p3"], setup="diagonal"),
            recording(3, ["p3", "p3"], start=5),
        )
    )
    assert table(rows)["team_accuracy"] == (1, 4)
    assert table(rows)["swapped_recordings"] == (1, 2)
    assert table(rows, "dtl_low")["swapped_recordings"] == (0, 1)
    assert table(rows, "diagonal")["swapped_recordings"] == (1, 1)


def test_the_notes_give_the_serve_counts_behind_each_swap():
    swapped = video(
        1,
        run=event_log(V1, serves("p3", "p4", "p1")),
        rallies=rally_labels(V1, serves("p1", "p2", "p1")),
    )
    named = video(2, run=event_log(V2, serves("p1")), rallies=rally_labels(V2, serves("p1")))
    assert swap_notes(eval_set(swapped, named)) == [
        f"{V1}: the run's teams A and B are swapped before scoring. The serving team matches gold "
        "on 2 of 3 matched rallies with the swap, and on 1 without it."
    ]
