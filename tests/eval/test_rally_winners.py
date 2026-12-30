"""The rally-winner rows (docs/EVAL.md, "Rally-winner rows")."""

from typing import Any

import pytest

from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.rallies import RallyLabels
from dinkdata.eval.rally_winners import score_rally_winners
from dinkdata.eval.score import METRICS as DECLARED
from tests.eval.rally_logs import at, eval_set, event_log, rally_labels, video

V1, V2 = "v_5eed00000000e001", "v_5eed00000000e002"
METRICS = [
    "accuracy",
    "used_accuracy",
    "used_share",
    "used_accuracy_with_false_rallies",
    "settled_accuracy",
    "settled_share",
    "unsettled_accuracy",
    "last_rally_accuracy",
    "games_with_deviations_accuracy",
    "games_without_deviations_accuracy",
]


def winners(log: EventLog, *calls: str | None) -> EventLog:
    """`log` with each rally's winner in time order: "A", "B", None for unknown, or "replay"."""
    data = log.model_dump(mode="json", by_alias=True)
    rallies = [r for g in data["games"] for r in g["rallies"]]
    for rally, call in zip(rallies, calls, strict=True):
        winner = None if call == "replay" else call
        rally["winner_team"] = winner
        rally["winner_source"] = None if winner is None else "ball"
        rally["replay"] = call == "replay"
    return EventLog.model_validate(data)


def sure(log: EventLog, *confs: float) -> EventLog:
    """`log` with each rally's `conf`, in time order."""
    data = log.model_dump(mode="json", by_alias=True)
    rallies = [r for g in data["games"] for r in g["rallies"]]
    for rally, conf in zip(rallies, confs, strict=True):
        rally["conf"] = conf
    return EventLog.model_validate(data)


Labelled = tuple[float, float, str, str, str | None, list[str]]
"""A rally gold rally's start_t, end_t, server, score_before, winner and rule deviations."""


def labels(*games: tuple[list[Labelled], dict[str, int]]) -> RallyLabels:
    """Rally gold of `games`, each its rallies and final score. Every game was cut off."""
    out: list[dict[str, Any]] = []
    for g, (rallies, final) in enumerate(games, start=1):
        out.append(
            {
                "id": f"g{g}",
                "start_t": rallies[0][0] - 1.0,
                "end_t": rallies[-1][1] + 1.0,
                "target": 11,
                "finished": False,
                "winner_team": None,
                "final_score": final,
                "rallies": [
                    {
                        "id": f"g{g}_r{r}",
                        "start_t": start_t,
                        "end_t": end_t,
                        "serve": {
                            "server": server,
                            "side": "right",
                            "receiver": "p3" if server in ("p1", "p2") else "p1",
                            "conf": 1.0,
                        },
                        "score_before": score,
                        "winner_team": winner,
                        "replay": False,
                        "rule_deviations": [{"type": d, "conf": 1.0} for d in deviations],
                    }
                    for r, (start_t, end_t, server, score, winner, deviations) in enumerate(
                        rallies, start=1
                    )
                ],
            }
        )
    return RallyLabels.model_validate(
        {"schema": "dinkdata.rallies/v2", "video_id": V1, "labeller": "marti", "games": out}
    )


CLEAN: tuple[list[Labelled], dict[str, int]] = (
    [
        (10, 18, "p1", "0-0-2", "A", []),
        (20, 28, "p1", "1-0-2", "B", []),
        (30, 38, "p3", "0-1-1", "B", []),
    ],
    {"A": 1, "B": 1},
)
"""A game with no rule deviation: the same server, then the other team, then the last rally."""
DEVIATED: tuple[list[Labelled], dict[str, int]] = (
    [
        (110, 118, "p1", "0-0-2", "B", []),
        (120, 128, "p2", "0-0-1", "A", ["missed_side_out"]),
        (130, 138, "p2", "1-0-1", "A", []),
    ],
    {"A": 2, "B": 0},
)
"""Team A loses the first serve of the game and keeps the serve: the partner, the same server,
then the last rally."""


def table(rows, setup="all"):
    """metric: (value, n) for the `setup` rows that are ok, and metric: reason for the rest."""
    return {
        r.metric: (r.value, r.n) if r.status == "ok" else r.reason for r in rows if r.setup == setup
    }


def scored(*videos):
    return table(score_rally_winners(eval_set(*videos)))


def test_the_next_gold_serve_puts_each_matched_rally_in_its_group():
    # The same server, the other team, the partner, then the last rally.
    gold = winners(
        event_log(V1, [at(10, 18, "p1"), at(20, 28, "p1"), at(30, 38, "p3"), at(40, 48, "p4")]),
        "A",
        "B",
        "B",
        "A",
    )
    run = winners(
        event_log(V1, [at(10, 18, "p1"), at(20, 28, "p1"), at(30, 38, "p3"), at(40, 48, "p4")]),
        "A",
        "A",
        "B",
        "A",
    )
    got = scored(video(1, run=run, events=gold))
    assert got["accuracy"] == (0.75, 4)
    assert got["settled_accuracy"] == (0.5, 2)
    assert got["unsettled_accuracy"] == (1, 1)
    assert got["last_rally_accuracy"] == (1, 1)


def test_the_group_comes_from_gold_even_when_the_next_gold_rally_has_no_match():
    # The run misses the second rally, and puts the first rally's partner serve on p1.
    gold = winners(event_log(V1, [at(10, 18, "p1"), at(20, 28, "p2")]), "B", "A")
    run = winners(event_log(V1, [at(10, 18, "p1"), at(40, 48, "p1")]), "B", "A")
    got = scored(video(1, run=run, events=gold))
    assert got["accuracy"] == (1, 1)
    assert got["unsettled_accuracy"] == (1, 1)
    assert got["settled_accuracy"] == "no matched rally is settled by the next serve"
    assert got["last_rally_accuracy"] == "no game's last rally was matched"


def test_a_replay_is_left_out_and_the_rally_before_it_takes_its_serve_as_next():
    # The first rally's next serve is the replay's, by the other team, so it is settled.
    gold = winners(
        event_log(V1, [at(10, 18, "p1"), at(20, 28, "p3"), at(30, 38, "p3")]), "B", "replay", "A"
    )
    run = winners(
        event_log(V1, [at(10, 18, "p1"), at(20, 28, "p3"), at(30, 38, "p3")]), "B", "A", "B"
    )
    got = scored(video(1, run=run, events=gold))
    assert got["accuracy"] == (0.5, 2)
    assert got["settled_accuracy"] == (1, 1)
    assert got["last_rally_accuracy"] == (0, 1)


def test_an_unknown_gold_winner_is_left_out_and_an_unknown_run_winner_is_wrong():
    gold = winners(
        event_log(V1, [at(10, 18, "p1"), at(20, 28, "p3"), at(30, 38, "p4")]), None, "A", "B"
    )
    run = winners(
        event_log(V1, [at(10, 18, "p1"), at(20, 28, "p3"), at(30, 38, "p4")]), "A", None, "B"
    )
    got = scored(video(1, run=run, events=gold))
    assert got["accuracy"] == (0.5, 2)
    assert got["unsettled_accuracy"] == (0, 1)
    assert got["settled_accuracy"] == "no matched rally is settled by the next serve"


def test_games_with_and_without_rule_deviations_are_reported_apart():
    gold = labels(CLEAN, DEVIATED)
    run = winners(
        event_log(
            V1,
            [at(10, 18, "p1"), at(20, 28, "p1"), at(30, 38, "p3")],
            [at(110, 118, "p1"), at(120, 128, "p2"), at(130, 138, "p2")],
        ),
        *("A", "B", "B"),
        *("A", "B", "A"),
    )
    got = scored(video(1, run=run, rallies=gold))
    assert got["games_without_deviations_accuracy"] == (1, 3)
    assert got["games_with_deviations_accuracy"] == (pytest.approx(1 / 3), 3)
    assert got["accuracy"] == (pytest.approx(4 / 6), 6)
    assert got["settled_accuracy"] == (pytest.approx(2 / 3), 3)
    assert got["unsettled_accuracy"] == (0, 1)
    assert got["last_rally_accuracy"] == (1, 2)


def test_an_event_gold_game_takes_its_rule_deviations_from_the_rally_gold_it_replaces():
    events = winners(
        event_log(V1, [at(110, 118, "p1"), at(120, 128, "p2"), at(130, 138, "p2")]), "B", "A", "A"
    )
    run = winners(
        event_log(V1, [at(110, 118, "p1"), at(120, 128, "p2"), at(130, 138, "p2")]), "B", "A", "A"
    )
    got = scored(video(1, run=run, events=events, rallies=labels(DEVIATED)))
    assert got["games_with_deviations_accuracy"] == (1, 3)
    assert got["games_without_deviations_accuracy"] == "every game has a gold rule deviation"


def test_an_event_gold_game_without_rally_gold_is_in_neither_deviation_row():
    gold = winners(event_log(V1, [at(10, 18, "p1"), at(20, 28, "p1")]), "A", "A")
    run = winners(event_log(V1, [at(10, 18, "p1"), at(20, 28, "p1")]), "A", "A")
    got = scored(video(1, run=run, events=gold))
    assert got["accuracy"] == (1, 2)
    no_labels = "no game has rally gold, which records rule deviations"
    assert got["games_with_deviations_accuracy"] == no_labels
    assert got["games_without_deviations_accuracy"] == no_labels


def test_only_matched_rallies_inside_gold_games_count():
    gold = winners(event_log(V1, [at(10, 18, "p1"), at(20, 28, "p3")]), "B", "B")
    # The second serve is 4 s late, and a game outside gold has two more rallies.
    run = winners(
        event_log(V1, [at(10, 18, "p1"), at(24, 28, "p3")], [at(60, 68), at(70, 78)]),
        "B",
        "B",
        "A",
        "A",
    )
    got = scored(video(1, run=run, events=gold))
    assert got["accuracy"] == (1, 1)


def test_rallies_pair_by_serve_time_whatever_their_ends():
    """Gold starts the first rally 0.9 s late, the run ends the second 9 s late, and it has a false
    serve 2 s before the third. All three real serves are judged, and the false one isn't."""
    gold = labels(
        (
            [
                (10.9, 18, "p1", "0-0-2", "A", []),
                (20, 28, "p1", "1-0-2", "B", []),
                (40, 48, "p3", "0-1-1", "B", []),
            ],
            {"A": 1, "B": 1},
        )
    )
    run = winners(
        event_log(V1, [at(10, 18, "p1"), at(20, 37, "p1"), at(38, 39.5, "p1"), at(40, 48, "p3")]),
        *("A", "A", "A", "B"),
    )
    got = scored(video(1, run=run, rallies=gold))
    assert got["accuracy"] == (pytest.approx(2 / 3), 3)
    assert got["settled_accuracy"] == (0.5, 2)
    assert got["last_rally_accuracy"] == (1, 1)


def test_the_settled_share_counts_every_gold_rally_with_a_winner_matched_or_not():
    """CLEAN settles its first two rallies. DEVIATED settles only its second, after the partner
    served next. Each game's last rally isn't settled. The run matches no rally."""
    run = event_log(V1, [at(500, 508)])
    got = scored(video(1, run=run, rallies=labels(CLEAN, DEVIATED)))
    assert got["settled_share"] == pytest.approx((3 / 6, 6))
    assert got["settled_accuracy"] == "no matched rally is settled by the next serve"


def test_the_settled_share_leaves_out_replays_and_unknown_winners():
    gold = winners(
        event_log(V1, [at(10, 18, "p1"), at(20, 28, "p1"), at(30, 38, "p3"), at(40, 48, "p3")]),
        *("replay", None, "B", "B"),
    )
    got = scored(video(1, run=event_log(V2, [at(500, 508)]), events=gold))
    assert got["settled_share"] == (0.5, 2)


def used(got):
    """The three used-winner rows of a table, in order."""
    return [got[m] for m in METRICS[1:4]]


THREE = [at(10, 18, "p1"), at(20, 28, "p1"), at(30, 38, "p3")]


def test_a_winner_is_used_only_above_a_conf_of_one_half():
    gold = winners(event_log(V1, THREE), "A", "B", "B")
    run = sure(winners(event_log(V1, THREE), "A", "A", "A"), 0.51, 0.5, 0.9)
    got = scored(video(1, run=run, events=gold))
    assert used(got) == [(0.5, 2), (pytest.approx(2 / 3), 3), (0.5, 2)]
    assert got["accuracy"] == (pytest.approx(1 / 3), 3)


def test_a_run_rally_with_no_winner_or_a_replay_has_no_used_winner():
    gold = winners(event_log(V1, THREE), "A", "B", "B")
    run = winners(event_log(V1, THREE), "A", None, "replay")
    got = scored(video(1, run=run, events=gold))
    assert used(got) == [(1, 1), (pytest.approx(1 / 3), 3), (1, 1)]
    assert got["accuracy"] == (pytest.approx(1 / 3), 3)


def test_a_missed_rally_lowers_only_the_used_share():
    gold = winners(event_log(V1, THREE), "A", "B", "B")
    run = winners(event_log(V1, [THREE[0], THREE[2]]), "A", "B")
    got = scored(video(1, run=run, events=gold))
    assert used(got) == [(1, 2), (pytest.approx(2 / 3), 3), (1, 2)]


def test_a_used_winner_in_a_false_rally_is_wrong_only_in_the_row_with_false_rallies():
    """The run has five false rallies in the gold game. Two have a used winner. The others have an
    unsure winner, no winner, and a replay."""
    gold = winners(event_log(V1, [at(10, 18, "p1"), at(80, 88, "p3")]), "A", "B")
    false = [at(20, 22), at(30, 32), at(40, 42), at(50, 52), at(60, 62)]
    run = winners(
        event_log(V1, [at(10, 18, "p1"), *false, at(80, 88, "p3")]),
        *("A", "A", "B", "A", None, "replay", "B"),
    )
    run = sure(run, 0.9, 0.9, 0.9, 0.5, 0.9, 0.9, 0.9)
    got = scored(video(1, run=run, events=gold))
    assert used(got) == [(1, 2), (1, 2), (0.5, 4)]


@pytest.mark.parametrize("end", [36.5, 60.0])
def test_a_false_rally_is_in_a_gold_game_by_its_start_whatever_its_end(end):
    # The gold game spans 9 to 39 s. A rally from 36 to 60 s has its middle outside the game.
    gold = winners(event_log(V1, [at(10, 18, "p1"), at(30, 38, "p3")]), "A", "B")
    run = winners(
        event_log(V1, [at(10, 18, "p1"), at(30, 32, "p3"), at(36, end)], [at(70, 78)]),
        *("A", "B", "A", "A"),
    )
    got = scored(video(1, run=run, events=gold))
    assert used(got) == [(1, 2), (1, 2), (pytest.approx(2 / 3), 3)]


def test_a_gold_rally_with_no_known_winner_or_a_replay_is_in_no_used_row():
    """Their run rallies pair with a real rally, so they aren't false either."""
    gold = winners(event_log(V1, THREE), None, "replay", "B")
    run = winners(event_log(V1, THREE), "A", "A", "B")
    got = scored(video(1, run=run, events=gold))
    assert used(got) == [(1, 1), (1, 1), (1, 1)]


def test_used_winners_are_read_through_the_recordings_team_choice():
    gold = winners(event_log(V1, THREE), "A", "B", "B")
    swapped = [at(10, 18, "p3"), at(20, 28, "p3"), at(30, 38, "p1")]
    run = winners(event_log(V1, swapped), "B", "A", "B")
    got = scored(video(1, run=run, events=gold))
    assert used(got) == [(pytest.approx(2 / 3), 3), (1, 3), (pytest.approx(2 / 3), 3)]


def test_a_gold_video_the_run_skipped_has_no_used_winner_in_any_rally():
    gold = winners(event_log(V1, THREE), "A", "B", "B")
    found = video(1, run=gold, events=gold)
    skipped = video(2, events=gold, setup="diagonal")
    rows = score_rally_winners(eval_set(found, skipped))
    assert used(table(rows)) == [(1, 3), (0.5, 6), (1, 3)]
    assert used(table(rows, "diagonal")) == [
        "diagonal: no run rally matched to a gold rally with a known winner has a used winner",
        (0, 3),
        "diagonal: no run rally in the gold games has a used winner",
    ]


def test_with_only_false_rallies_every_used_winner_is_wrong():
    gold = winners(event_log(V1, [at(10, 18, "p1"), at(30, 38, "p3")]), "A", "B")
    run = winners(event_log(V1, [at(20, 28)]), "A")
    got = scored(video(1, run=run, events=gold))
    assert used(got) == [
        "no run rally matched to a gold rally with a known winner has a used winner",
        (0, 2),
        (0, 1),
    ]


def test_used_accuracy_and_share_are_better_higher_and_the_false_rally_row_is_information():
    directions = {m.name: m.better for m in DECLARED if m.stage == "rally_winners"}
    assert [directions[m] for m in METRICS[:4]] == ["higher", "higher", "higher", "information"]


def test_rows_are_given_per_setup_with_intervals_over_games():
    gold = winners(event_log(V1, [at(10, 18, "p1"), at(20, 28, "p3")]), "B", "A")
    right = video(1, run=gold, events=gold)
    wrong_run = winners(event_log(V2, [at(10, 18, "p1"), at(20, 28, "p3")]), "A", "B")
    wrong = video(2, run=wrong_run, events=gold, setup="diagonal")
    rows = score_rally_winners(eval_set(right, wrong))
    accuracy = {r.setup: (r.value, r.lo, r.hi, r.n) for r in rows if r.metric == "accuracy"}
    assert accuracy == {"all": (0.5, 0, 1, 4), "dtl_low": (1, 1, 1, 2), "diagonal": (0, 0, 0, 2)}


def test_a_gold_video_the_run_skipped_is_left_out_of_every_row():
    gold = winners(event_log(V1, [at(10, 18, "p1"), at(20, 28, "p3")]), "B", "A")
    found = video(1, run=gold, events=gold)
    skipped = video(2, events=gold, setup="diagonal")
    rows = score_rally_winners(eval_set(found, skipped))
    assert table(rows)["accuracy"] == (1, 2)
    assert table(rows, "diagonal")["accuracy"] == (
        "diagonal: no run rally matched a gold rally with a known winner"
    )


def test_a_skipped_video_with_rally_gold_gives_a_reason_in_the_deviation_rows():
    gold = winners(event_log(V1, [at(10, 18, "p1"), at(20, 28, "p3")]), "B", "A")
    found = video(1, run=gold, events=gold)
    skipped = video(2, rallies=labels(CLEAN, DEVIATED), setup="diagonal")
    rows = score_rally_winners(eval_set(found, skipped))
    skip = "diagonal: no run rally matched a gold rally with a known winner"
    assert table(rows, "diagonal")["games_with_deviations_accuracy"] == skip
    assert table(rows, "diagonal")["games_without_deviations_accuracy"] == skip


def test_with_no_judged_rally_anywhere_the_deviation_rows_still_have_a_reason():
    gold = labels(CLEAN, DEVIATED)
    run = event_log(V2, [at(500, 508)])
    rows = score_rally_winners(eval_set(video(1, rallies=gold), video(2, run=run, events=run)))
    skip = "no run rally matched a gold rally with a known winner"
    assert table(rows)["games_with_deviations_accuracy"] == skip
    assert table(rows)["games_without_deviations_accuracy"] == skip


def test_every_row_is_a_share_of_matched_rallies_never_a_count():
    gold = labels(CLEAN, DEVIATED)
    run = winners(
        event_log(
            V1,
            [at(10, 18, "p1"), at(20, 28, "p1"), at(30, 38, "p3")],
            [at(110, 118, "p1"), at(120, 128, "p2"), at(130, 138, "p2")],
        ),
        *("A", "A", "A"),
        *("A", "A", "A"),
    )
    rows = score_rally_winners(eval_set(video(1, run=run, rallies=gold)))
    assert [r.metric for r in rows if r.setup == "all"] == METRICS
    assert all(0 <= r.value <= 1 for r in rows if r.value is not None)


def test_with_no_events_json_on_any_video_every_row_is_not_run():
    es = eval_set(video(1, rallies=rally_labels(V1, [at(10, 18)])))
    rows = score_rally_winners(es)
    assert [(r.metric, r.status, r.reason) for r in rows] == [
        (m, "not_run", "the run has no events.json") for m in METRICS
    ]


def test_with_no_rally_or_event_gold_every_row_is_not_measured():
    rows = score_rally_winners(eval_set(video(1, run=event_log(V1, [at(10, 18)]))))
    assert [(r.metric, r.status, r.reason) for r in rows] == [
        (m, "not_measured", "no video has rally gold or full-event gold") for m in METRICS
    ]


# One A/B team choice per recording

SERVERS = ["p1", "p1", "p3"]


def recording(servers: list[str], *calls: str | None) -> EventLog:
    """A run of three rallies at CLEAN's times, with these servers and winners."""
    times = [(10, 18), (20, 28), (30, 38)]
    specs = [at(a, b, p) for (a, b), p in zip(times, servers, strict=True)]
    return winners(event_log(V1, specs), *calls)


def test_a_swapped_recording_has_its_winners_swapped_too():
    # Gold's winners are A, B, B. The run says the same with A and B the other way round.
    run = recording(["p3", "p3", "p1"], "B", "A", "A")
    got = scored(video(1, run=run, rallies=labels(CLEAN)))
    assert got["accuracy"] == (1, 3)
    assert got["settled_accuracy"] == (1, 2)
    assert got["last_rally_accuracy"] == (1, 1)
    assert got["games_without_deviations_accuracy"] == (1, 3)


def test_an_unknown_winner_in_a_swapped_recording_is_still_wrong():
    run = recording(["p3", "p3", "p1"], "B", None, "A")
    assert scored(video(1, run=run, rallies=labels(CLEAN)))["accuracy"] == (pytest.approx(2 / 3), 3)


@pytest.mark.parametrize("servers", [SERVERS, ["p1", "p3", "p3"]])
def test_the_winners_never_affect_the_choice(servers):
    # Every winner would be right with a swap, but the serving teams fit better as named.
    run = recording(servers, "B", "A", "A")
    assert scored(video(1, run=run, rallies=labels(CLEAN)))["accuracy"] == (0, 3)
