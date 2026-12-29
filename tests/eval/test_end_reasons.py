"""The end-reason rows (docs/EVAL.md, "End-reason rows")."""

from dinkdata.contracts.game_log import EventLog
from dinkdata.eval.end_reasons import end_reason_notes, score_end_reasons
from tests.eval.rally_logs import at, eval_set, event_log, rally_labels, video

V1 = "v_5eed00000000e001"
GIVEN, ACCURACY = "end_reason_given", "end_reason_accuracy"
FOUR = [at(10, 18), at(20, 28), at(30, 38), at(40, 48)]


def ended(log: EventLog, *reasons: str | None) -> EventLog:
    """`log` with each rally's end reason, in time order."""
    data = log.model_dump(mode="json", by_alias=True)
    rallies = [r for g in data["games"] for r in g["rallies"]]
    for rally, reason in zip(rallies, reasons, strict=True):
        rally["end_reason"] = reason
    return EventLog.model_validate(data)


def table(rows):
    """(setup, metric): (value, n) for the rows that are ok, and the reason for the rest."""
    return {
        (r.setup, r.metric): (r.value, r.n) if r.status == "ok" else r.reason
        for r in rows
        if r.stage == "events"
    }


def scored(*videos):
    return table(score_end_reasons(eval_set(*videos)))


def test_accuracy_is_over_the_rallies_with_an_end_reason_and_given_over_all_of_them():
    gold = ended(event_log(V1, FOUR), "net", "out", "double_bounce", "fault")
    run = ended(event_log(V1, FOUR), "net", "unreturned", "double_bounce", None)
    got = scored(video(1, run=run, events=gold))
    for setup in ("all", "dtl_low"):
        assert got[setup, GIVEN] == (3 / 4, 4)
        assert got[setup, ACCURACY] == (2 / 3, 3)


def test_a_gold_unexplained_is_in_neither_row_whatever_the_run_says():
    gold = ended(event_log(V1, FOUR), "net", "unexplained", "unexplained", "unexplained")
    run = ended(event_log(V1, FOUR), "net", "out", None, "unexplained")
    es = eval_set(video(1, run=run, events=gold))
    got = table(score_end_reasons(es))
    assert got["all", GIVEN] == (1, 1)
    assert got["all", ACCURACY] == (1, 1)
    (note,) = end_reason_notes(es)
    assert "3 of 4" in note


def test_an_unexplained_from_the_run_gives_no_end_reason():
    gold = ended(event_log(V1, FOUR[:2]), "net", "out")
    run = ended(event_log(V1, FOUR[:2]), "net", "unexplained")
    got = scored(video(1, run=run, events=gold))
    assert got["all", GIVEN] == (1 / 2, 2)
    assert got["all", ACCURACY] == (1, 1)


def test_rallies_pair_by_serve_within_3_seconds_whatever_their_ends():
    gold = ended(event_log(V1, [at(10, 18), at(30, 38), at(50, 58)]), "net", "out", "net")
    # The first starts 3 s late and ends far off, the second starts 3.1 s late, and the third
    # is missed.
    run = ended(event_log(V1, [at(13, 25), at(33.1, 38)]), "net", "out")
    got = scored(video(1, run=run, events=gold))
    assert got["all", GIVEN] == (1, 1)
    assert got["all", ACCURACY] == (1, 1)


def test_a_replay_counts():
    log = ended(event_log(V1, FOUR[:1]), "net").model_dump(mode="json", by_alias=True)
    log["games"][0]["rallies"][0]["replay"] = True
    gold = EventLog.model_validate(log)
    run = ended(event_log(V1, FOUR[:1]), "out")
    assert scored(video(1, run=run, events=gold))["all", ACCURACY] == (0, 1)


def test_each_camera_setup_has_its_own_rows():
    gold = ended(event_log(V1, FOUR[:2]), "net", "out")
    wrong = ended(event_log(V1, FOUR[:2]), "out", None)
    got = scored(
        video(1, run=gold, events=gold, setup="dtl_low"),
        video(2, run=wrong, events=gold, setup="diagonal"),
    )
    assert got["all", GIVEN] == (3 / 4, 4)
    assert got["all", ACCURACY] == (2 / 3, 3)
    assert got["dtl_low", ACCURACY] == (1, 2)
    assert got["diagonal", GIVEN] == (1 / 2, 2)
    assert got["diagonal", ACCURACY] == (0, 1)


def test_rally_gold_and_unfinished_event_gold_are_not_scored():
    run = ended(event_log(V1, FOUR[:1], FOUR[2:3]), "net", "net")
    gold = ended(event_log(V1, FOUR[:1]), "net")
    unfinished = event_log(V1, FOUR[:1], reviewed=False)
    got = scored(
        video(1, run=run, events=gold, rallies=rally_labels(V1, FOUR[:1], FOUR[2:3])),
        video(2, run=run, events=unfinished, rallies=rally_labels(V1, FOUR[:1])),
        video(3, run=run, rallies=rally_labels(V1, FOUR[:1]), setup="diagonal"),
    )
    assert got == {(s, m): (1, 1) for s in ("all", "dtl_low") for m in (GIVEN, ACCURACY)}


def test_a_video_the_run_skipped_is_left_out():
    gold = ended(event_log(V1, FOUR[:1]), "net")
    got = scored(video(1, run=gold, events=gold), video(2, events=gold, setup="diagonal"))
    assert got["all", GIVEN] == (1, 1)
    assert got["diagonal", GIVEN] == (
        "diagonal: no run rally matched a gold rally with a known end reason"
    )


def test_a_run_that_gives_no_end_reason_has_no_accuracy():
    gold = ended(event_log(V1, FOUR[:1]), "net")
    run = ended(event_log(V1, FOUR[:1]), None)
    got = scored(video(1, run=run, events=gold))
    assert got["all", GIVEN] == (0, 1)
    assert got["all", ACCURACY] == "the run gives no end reason on a matched rally"


def test_the_rows_say_why_nothing_was_scored():
    gold = ended(event_log(V1, FOUR[:1]), "net")
    assert set(scored(video(1, events=gold)).values()) == {"the run has no events.json"}
    assert set(scored(video(1, run=gold)).values()) == {"no video has full-event gold"}
    assert end_reason_notes(eval_set(video(1, run=gold))) == []
