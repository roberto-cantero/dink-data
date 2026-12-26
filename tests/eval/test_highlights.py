"""The highlights rows (docs/EVAL.md, "Highlights rows")."""

import pytest

from dinkdata.eval.highlights import highlight_notes, score_highlights
from tests.eval.clips import highlights
from tests.eval.event_logs import reviewed
from tests.eval.rally_logs import at, eval_set, event_log, rally_labels, video

V1, V2 = "v_5eed00000000e001", "v_5eed00000000e002"
WHOLE, OUTSIDE = "clips_with_whole_rally", "outside_gold_games"


def table(rows, setup="all"):
    """metric: (value, n), or the status and reason when the row isn't ok. test_winner_clips.py
    tests the winner rows."""
    return {
        r.metric: (r.value, r.n) if r.status == "ok" else (r.status, r.reason)
        for r in rows
        if r.setup == setup and "winner" not in r.metric
    }


def test_a_clip_must_hold_its_whole_gold_rally_and_end_before_the_next_gold_serve():
    """The first clip passes. The second holds its run rally but starts after the gold serve.
    The third ends before the run's next serve but runs into the gold one."""
    gold = rally_labels(V1, [at(10, 18), at(20, 28), at(30, 38), at(40, 48)])
    run = event_log(V1, [at(10.2, 18), at(20.3, 28), at(30, 38), at(40.4, 48)])
    clips = highlights(V1, ("g1_r1", 9.5, 18.5), ("g1_r2", 20.2, 28.5), ("g1_r3", 29.5, 40.2))
    rows = score_highlights(eval_set(video(1, run=run, rallies=gold, highlights=clips)))
    assert table(rows) == {WHOLE: (pytest.approx(1 / 3), 3), OUTSIDE: (0, 1)}


def test_a_clip_judges_the_gold_rally_its_run_rally_overlaps():
    """The run's second rally ends 1 s after gold, so the rally rows don't pair it, but its
    clip still holds the whole gold rally."""
    gold = rally_labels(V1, [at(10, 18), at(20, 28)])
    run = event_log(V1, [at(10, 18), at(20, 29)])
    clips = highlights(V1, ("g1_r1", 9.5, 18.5), ("g1_r2", 19.5, 29.5))
    rows = score_highlights(eval_set(video(1, run=run, rallies=gold, highlights=clips)))
    assert table(rows)[WHOLE] == (1, 2)


def test_a_clip_whose_run_rally_spans_two_gold_rallies_fails():
    """The run joins the gold rallies at 10 s and 14 s into one. Its clip holds the whole later
    rally, which it overlaps longer, but it also shows the earlier one, so it fails."""
    gold = rally_labels(V1, [at(10, 12), at(14, 28)])
    run = event_log(V1, [at(10, 28)])
    clips = highlights(V1, ("g1_r1", 9.5, 28.5))
    rows = score_highlights(eval_set(video(1, run=run, rallies=gold, highlights=clips)))
    assert table(rows)[WHOLE] == (0, 1)


def test_a_clip_whose_run_rally_overlaps_no_gold_rally_fails():
    """The run finds a rally in the gap between two gold rallies, inside the gold game."""
    gold = rally_labels(V1, [at(10, 18), at(30, 38)])
    run = event_log(V1, [at(10, 18), at(20, 26), at(30, 38)])
    clips = highlights(V1, ("g1_r1", 9.5, 18.5), ("g1_r2", 19.5, 27.5))
    rows = score_highlights(eval_set(video(1, run=run, rallies=gold, highlights=clips)))
    assert table(rows)[WHOLE] == (0.5, 2)


def test_a_clip_outside_every_gold_game_is_left_out_and_counted_apart():
    gold = rally_labels(V1, [at(10, 18), at(20, 28)])
    run = event_log(V1, [at(10, 18), at(20, 28)], [at(60, 68)])
    clips = highlights(V1, ("g1_r1", 9.5, 18.5), ("g2_r1", 59.5, 68.5))
    rows = score_highlights(eval_set(video(1, run=run, rallies=gold, highlights=clips)))
    assert table(rows) == {WHOLE: (1, 1), OUTSIDE: (1, 1)}


def test_a_run_rally_paired_only_by_its_serve_goes_by_its_time_span():
    """The run's second serve is on gold's, but its rally ends 32 s late, so its middle is outside
    the gold game and its clip counts there. The 3 s serve pairing doesn't place clips."""
    gold = rally_labels(V1, [at(10, 18), at(20, 28)])
    run = event_log(V1, [at(10, 18), at(20, 60)])
    clips = highlights(V1, ("g1_r1", 9.5, 18.5), ("g1_r2", 19.5, 60.5))
    rows = score_highlights(eval_set(video(1, run=run, rallies=gold, highlights=clips)))
    assert table(rows) == {WHOLE: (1, 1), OUTSIDE: (1, 1)}


def test_full_event_gold_gives_the_rally_times_when_it_has_the_game():
    """Rally gold starts the first rally 0.6 s late, but event gold replaces it."""
    events = event_log(V1, [at(10, 18), at(20, 28)])
    rallies = rally_labels(V1, [at(10.6, 18), at(20, 28)])
    run = event_log(V1, [at(10.3, 18), at(20, 28)])
    clips = highlights(V1, ("g1_r1", 10.1, 18.5), ("g1_r2", 19.9, 28.2))
    vid = video(1, run=run, events=events, rallies=rallies, highlights=clips)
    assert table(score_highlights(eval_set(vid)))[WHOLE] == (0.5, 2)


def test_a_clip_in_an_unfinished_game_without_rally_gold_counts_nowhere():
    gold = reviewed(event_log(V1, [at(10, 18)], [at(60, 68)]), but=["g2_r1"])
    run = event_log(V1, [at(10, 18)], [at(60, 68)])
    clips = highlights(V1, ("g1_r1", 9.5, 18.5), ("g2_r1", 59.5, 68.5))
    rows = score_highlights(eval_set(video(1, run=run, events=gold, highlights=clips)))
    assert table(rows) == {WHOLE: (1, 1), OUTSIDE: (0, 1)}


def test_every_reels_clip_counts():
    """The same rally cut for two players gives two clips."""
    gold = rally_labels(V1, [at(10, 18)])
    run = event_log(V1, [at(10, 18)])
    p1 = highlights(V1, ("g1_r1", 9.5, 18.5))
    p3 = highlights(V1, ("g1_r1", 10.5, 18.5), player="p3")
    both = p1.model_copy(update={"reels": [*p1.reels, *p3.reels]})
    rows = score_highlights(eval_set(video(1, run=run, rallies=gold, highlights=both)))
    assert table(rows)[WHOLE] == (0.5, 2)


def test_a_gold_video_without_highlights_json_adds_no_clips_and_is_listed():
    gold = rally_labels(V1, [at(10, 18)])
    run = event_log(V1, [at(10, 18)])
    clipped = video(1, run=run, rallies=gold, highlights=highlights(V1, ("g1_r1", 9.5, 18.5)))
    skipped = video(2, run=event_log(V2, [at(10, 18)]), rallies=rally_labels(V2, [at(10, 18)]))
    es = eval_set(clipped, skipped)
    assert table(score_highlights(es)) == {WHOLE: (1, 1), OUTSIDE: (0, 1)}
    assert highlight_notes(es) == [
        f"{V2} has gold games but no highlights.json in the run, so it has no clips to score."
    ]


def test_no_highlights_json_anywhere_is_not_run():
    gold = rally_labels(V1, [at(10, 18)])
    es = eval_set(video(1, run=event_log(V1, [at(10, 18)]), rallies=gold))
    reason = "the run has no highlights.json"
    assert table(score_highlights(es)) == {WHOLE: ("not_run", reason), OUTSIDE: ("not_run", reason)}
    assert highlight_notes(es) == []


def test_no_gold_game_is_not_measured():
    clips = highlights(V1, ("g1_r1", 9.5, 18.5))
    es = eval_set(video(1, run=event_log(V1, [at(10, 18)]), highlights=clips))
    reason = "no video has rally gold or full-event gold"
    assert table(score_highlights(es))[WHOLE] == ("not_measured", reason)


def test_rows_split_by_camera_setup():
    gold = rally_labels(V1, [at(10, 18)])
    run = event_log(V1, [at(10, 18)])
    low = video(1, run=run, rallies=gold, highlights=highlights(V1, ("g1_r1", 9.5, 18.5)))
    late = highlights(V2, ("g1_r1", 10.5, 18.5))
    diagonal = video(
        2,
        run=event_log(V2, [at(10, 18)]),
        rallies=rally_labels(V2, [at(10, 18)]),
        highlights=late,
        setup="diagonal",
    )
    rows = score_highlights(eval_set(low, diagonal))
    assert table(rows)[WHOLE] == (0.5, 2)
    assert table(rows, "dtl_low")[WHOLE] == (1, 1)
    assert table(rows, "diagonal")[WHOLE] == (0, 1)
