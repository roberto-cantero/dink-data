"""The partner-identity rows (docs/EVAL.md, "Partner identity rows")."""

import pytest

from dinkdata.eval.partners import partner_notes, score_partners
from tests.eval.formations import formations
from tests.eval.rally_logs import at, eval_set, event_log, rally_labels, video

V1, V2 = "v_5eed00000000e001", "v_5eed00000000e002"
NEAR, FAR = "partner_identity_near", "partner_identity_far"


def table(rows, setup="all"):
    """metric: (value, n), or the status and reason when the row isn't ok."""
    return {
        r.metric: (r.value, r.n) if r.status == "ok" else (r.status, r.reason)
        for r in rows
        if r.setup == setup
    }


def test_each_serve_counts_for_the_half_its_team_stands_in():
    """Team A stands near: p1's serve is near and p3's is far. The run names p1's partner."""
    gold = rally_labels(V1, [at(10, 18, "p1"), at(20, 28, "p3"), at(30, 38, "p3")])
    run = event_log(V1, [at(10, 18, "p2"), at(20, 28, "p3"), at(30, 38, "p4")])
    players = formations((10, "near"), (20, "far"), (30, "far"))
    rows = score_partners(eval_set(video(1, run=run, rallies=gold, players=players)))
    assert table(rows) == {NEAR: (0, 1), FAR: (0.5, 2)}


def test_the_half_is_set_per_game_so_an_end_switch_moves_a_team():
    """Team A stands near in the first game and far in the second, after the teams switch."""
    gold = rally_labels(V1, [at(10, 18, "p1"), at(20, 28, "p3")], [at(110, 118, "p1")])
    run = event_log(V1, [at(10, 18, "p1"), at(20, 28, "p3")], [at(110, 118, "p2")])
    players = formations((10, "near"), (20, "far"), (110, "far"))
    rows = score_partners(eval_set(video(1, run=run, rallies=gold, players=players)))
    assert table(rows) == {NEAR: (1, 1), FAR: (pytest.approx(1 / 2), 2)}


def test_the_majority_of_a_games_formations_outvotes_one_wrong_formation():
    gold = rally_labels(V1, [at(10, 18, "p1"), at(20, 28, "p1"), at(30, 38, "p1")])
    run = event_log(V1, [at(10, 18, "p1"), at(20, 28, "p1"), at(30, 38, "p1")])
    players = formations((10, "near"), (20, "far"), (30, "near"))
    rows = score_partners(eval_set(video(1, run=run, rallies=gold, players=players)))
    assert table(rows)[NEAR] == (1, 3)


def test_serves_the_run_missed_are_left_out_but_still_vote_for_the_half():
    """Only the first rally matches. The two unmatched serves place team A near."""
    gold = rally_labels(V1, [at(10, 18, "p3"), at(20, 28, "p1"), at(30, 38, "p1")])
    run = event_log(V1, [at(10, 18, "p3")])
    players = formations((10, "near"), (20, "near"), (30, "near"))
    rows = score_partners(eval_set(video(1, run=run, rallies=gold, players=players)))
    assert table(rows)[FAR] == (1, 1)
    assert table(rows)[NEAR] == ("not_measured", "no matched rally with the serving team near")


def test_a_game_with_no_serve_formation_is_left_out_with_a_note():
    """Nobody is seen in the far half, so no serve shows which team stands where."""
    only_near = [(5.0, 43.0), (15.0, 29.0)]
    gold = rally_labels(V1, [at(10, 18)], [at(110, 118)])
    run = event_log(V1, [at(10, 18)], [at(110, 118, "p2")])
    players = formations((10, "near"), (110, only_near))
    es = eval_set(video(1, run=run, rallies=gold, players=players))
    assert table(score_partners(es)) == {
        NEAR: (1, 1),
        FAR: ("not_measured", "no matched rally with the serving team far"),
    }
    assert partner_notes(es) == [
        f"{V1} g2: no serve formation in players.parquet, so the partner-identity rows leave "
        "out 1 matched rally."
    ]


def test_no_game_with_a_serve_formation_is_not_measured():
    gold = rally_labels(V1, [at(10, 18)])
    players = formations((10, [(5.0, 43.0), (15.0, 29.0)]))
    rows = score_partners(
        eval_set(video(1, run=event_log(V1, [at(10, 18)]), rallies=gold, players=players))
    )
    reason = "no gold game has a players.parquet with a serve formation"
    assert table(rows) == {NEAR: ("not_measured", reason), FAR: ("not_measured", reason)}


def test_a_video_without_players_parquet_is_left_out_with_a_note():
    gold = rally_labels(V1, [at(10, 18)])
    run = event_log(V1, [at(10, 18)])
    with_players = video(1, run=run, rallies=gold, players=formations((10, "near")))
    without = video(
        2, run=event_log(V2, [at(10, 18, "p2")]), rallies=rally_labels(V2, [at(10, 18)])
    )
    es = eval_set(with_players, without)
    assert table(score_partners(es))[NEAR] == (1, 1)
    assert partner_notes(es) == [
        f"{V2} has gold games but no players.parquet in the run, so the partner-identity "
        "rows leave it out."
    ]


def test_a_matched_rally_from_full_event_gold_counts_too():
    gold = event_log(V1, [at(10, 18, "p1"), at(20, 28, "p3")])
    run = event_log(V1, [at(10.2, 18, "p1"), at(20, 28.3, "p4")])
    players = formations((10, "far"), (20, "near"))
    rows = score_partners(eval_set(video(1, run=run, events=gold, players=players)))
    assert table(rows) == {NEAR: (0, 1), FAR: (1, 1)}


def test_no_players_parquet_anywhere_is_not_run():
    gold = rally_labels(V1, [at(10, 18)])
    rows = score_partners(eval_set(video(1, run=event_log(V1, [at(10, 18)]), rallies=gold)))
    reason = "the run has no players.parquet"
    assert table(rows) == {NEAR: ("not_run", reason), FAR: ("not_run", reason)}
    assert partner_notes(eval_set(video(1, rallies=gold))) == []


def test_no_events_json_anywhere_is_not_run():
    gold = rally_labels(V1, [at(10, 18)])
    rows = score_partners(eval_set(video(1, rallies=gold, players=formations((10, "near")))))
    assert table(rows)[NEAR] == ("not_run", "the run has no events.json")


def test_no_rally_gold_is_not_measured():
    run = event_log(V1, [at(10, 18)])
    rows = score_partners(eval_set(video(1, run=run, players=formations((10, "near")))))
    reason = "no video has rally gold or full-event gold"
    assert table(rows)[FAR] == ("not_measured", reason)


def test_rows_split_by_camera_setup():
    gold = rally_labels(V1, [at(10, 18)])
    low = video(1, run=event_log(V1, [at(10, 18)]), rallies=gold, players=formations((10, "near")))
    gold2 = rally_labels(V2, [at(10, 18)])
    diagonal = video(
        2,
        run=event_log(V2, [at(10, 18, "p2")]),
        rallies=gold2,
        players=formations((10, "near")),
        setup="diagonal",
    )
    rows = score_partners(eval_set(low, diagonal))
    assert table(rows)[NEAR] == (0.5, 2)
    assert table(rows, "dtl_low")[NEAR] == (1, 1)
    assert table(rows, "diagonal")[NEAR] == (0, 1)
