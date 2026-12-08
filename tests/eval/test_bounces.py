"""The bounce rows: position error, in/out accuracy and close-call rate."""

import pytest

from dinkdata.eval.bounces import score_bounces, uncalibrated_notes
from tests.eval.event_logs import camera, edited, eval_set, late, studio_gold, video
from tests.stats.logs import bounce, game_log, hit, rally, unseen_bounce

TRUTH = game_log(
    [
        rally(hit("p1", 1), bounce(5, 8), hit("p3", 2), bounce(5, 36)),
        rally(hit("p1", 1), bounce(5, 8), hit("p3", 2), unseen_bounce()),
    ]
)
"""The bounces are e2, e4, e6 and e8. e8 wasn't seen."""
SEEN = {"e2": {"in": True}, "e4": {"in": True}, "e6": {"in": True}}


def values(rows) -> dict[tuple[str, str], tuple]:
    return {(r.setup, r.metric): (r.value, r.n, r.status) for r in rows}


def test_position_in_out_and_close_calls():
    cam = camera()
    run = edited(
        TRUTH,
        SEEN | {"e2": {"court_xy": [5, 10], "in": True}, "e4": {"in": False, "close_call": True}},
    )
    got = values(score_bounces(eval_set(video(1, studio_gold(TRUTH, cam), run, cam))))
    for setup in ("all", "dtl_high"):
        assert got[setup, "position_error_ft"] == (pytest.approx(2 / 3), 3, "ok")
        assert got[setup, "in_out_accuracy"] == (pytest.approx(2 / 3), 3, "ok")
        assert got[setup, "close_call_rate"] == (0.25, 4, "ok")


def test_a_bounce_the_run_gave_no_position_has_no_error_but_a_wrong_call():
    cam = camera()
    run = edited(TRUTH, SEEN | {"e2": {"image_xy": None, "court_xy": None, "in": None}})
    got = values(score_bounces(eval_set(video(1, studio_gold(TRUTH, cam), run, cam))))
    assert got["all", "position_error_ft"] == (pytest.approx(0, abs=1e-6), 2, "ok")
    assert got["all", "in_out_accuracy"] == (pytest.approx(2 / 3), 3, "ok")


def test_a_video_without_a_calibration_is_not_measured():
    cam = camera()
    gold = studio_gold(TRUTH, cam)
    blind = edited(TRUTH, camera=None)
    es = eval_set(
        video(1, gold, edited(TRUTH, SEEN), cam),
        # The camera was calibrated after the run, so gold can be mapped but the run can't.
        video(2, gold, blind, setup="diagonal", latest=cam),
    )
    rows = score_bounces(es)
    got = values(rows)
    assert got["all", "close_call_rate"] == (0.0, 4, "ok")
    for metric in ("position_error_ft", "in_out_accuracy", "close_call_rate"):
        assert got["all", metric] == got["dtl_high", metric]
        assert got["diagonal", metric] == (None, 0, "not_measured")
    assert {r.reason for r in rows if r.setup == "diagonal"} == {
        "diagonal: no events.json names a calibration"
    }
    (note,) = uncalibrated_notes(es)
    assert note.startswith("v_5eed00000000e002 has event gold, but")


def test_a_paired_bounce_just_after_the_gold_game_counts_as_a_run_bounce():
    cam = camera()
    log = game_log([rally(hit("p1", 1), bounce(5, 8))])
    games = log.model_dump(mode="json", by_alias=True)["games"]
    landing = games[0]["rallies"][0]["events"][1]
    end = {"end_frame": landing["frame"], "end_t": landing["t"]}
    games[0] |= end
    games[0]["rallies"][0] |= end
    gold = studio_gold(edited(log, games=games), cam)
    run = edited(log, {"e2": late(log, "e2", 1) | {"in": True, "close_call": True}})
    got = values(score_bounces(eval_set(video(1, gold, run, cam))))
    assert got["all", "close_call_rate"] == (1.0, 1, "ok")
    assert got["all", "in_out_accuracy"] == (1.0, 1, "ok")


def test_a_missed_video_is_left_out():
    cam = camera()
    gold = studio_gold(TRUTH, cam)
    es = eval_set(video(1, gold, edited(TRUTH, SEEN), cam), video(2, gold, None, latest=cam))
    assert {r.metric: r.n for r in score_bounces(es) if r.setup == "all"} == {
        "position_error_ft": 3,
        "in_out_accuracy": 3,
        "close_call_rate": 4,
    }
    assert uncalibrated_notes(es) == []


def test_no_events_json_is_not_run_and_no_gold_is_not_measured():
    cam = camera()
    rows = score_bounces(eval_set(video(1, studio_gold(TRUTH, cam), None, latest=cam)))
    assert [(r.metric, r.status) for r in rows] == [
        ("position_error_ft", "not_run"),
        ("in_out_accuracy", "not_run"),
        ("close_call_rate", "not_run"),
    ]
    rows = score_bounces(eval_set(video(1, None, TRUTH, cam)))
    assert {(r.setup, r.status) for r in rows} == {("all", "not_measured")}


def test_an_unfinished_game_is_left_out():
    cam = camera()
    one = rally(hit("p1", 1), bounce(5, 8))
    log = game_log([one], [one])
    # e4, the second game's bounce, is 2 ft off, called out and flagged.
    wrong = {"court_xy": [5, 10], "in": False, "close_call": True}
    run = edited(log, {"e2": {"in": True}, "e4": wrong})
    es = eval_set(video(1, studio_gold(log, cam), run, cam, unreviewed=["g2_r1"]))
    got = values(score_bounces(es))
    assert got["all", "position_error_ft"] == (pytest.approx(0, abs=1e-6), 1, "ok")
    assert got["all", "in_out_accuracy"] == (1.0, 1, "ok")
    assert got["all", "close_call_rate"] == (0.0, 1, "ok")


def test_no_finished_gold_game_is_not_measured_and_has_no_calibration_note():
    cam = camera()
    blind = edited(TRUTH, camera=None)
    es = eval_set(video(1, studio_gold(TRUTH, cam), blind, latest=cam, unreviewed=["g1_r1"]))
    assert {(r.setup, r.status, r.reason) for r in score_bounces(es)} == {
        ("all", "not_measured", "no full-event gold game is finished")
    }
    assert uncalibrated_notes(es) == []
