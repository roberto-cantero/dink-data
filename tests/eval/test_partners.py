"""The partner-identity rows (docs/EVAL.md, "Partner identity rows")."""

from dataclasses import replace

import pytest

from dinkdata.contracts.game_log import EventLog
from dinkdata.eval.partners import pair_ids, partner_notes, score_partners
from dinkdata.eval.rallies import rally_games
from tests.court.cameras import SETUPS, looking_at
from tests.eval.formations import formations
from tests.eval.rally_logs import at, eval_set, event_log, rally_labels, video

V1, V2 = "v_5eed00000000e001", "v_5eed00000000e002"
NEAR, FAR = "partner_identity_near", "partner_identity_far"
UNKNOWN_NEAR, UNKNOWN_FAR = "unknown_server_near", "unknown_server_far"
ALL_CORNERS = looking_at(**SETUPS["dtl_low"])
CORNERS_CUT = looking_at(10.0, 46.0, 5.0, (10.0, 20.0))


def table(rows, setup="all", metrics=(NEAR, FAR)):
    """metric: (value, n), or the status and reason when the row isn't ok."""
    return {
        r.metric: (r.value, r.n) if r.status == "ok" else (r.status, r.reason)
        for r in rows
        if r.setup == setup and r.metric in metrics
    }


def unknown(log: EventLog, *rally_ids: str) -> EventLog:
    """The run log with the servers of these rallies unknown: serve conf below 0.5."""
    games = []
    for game in log.games:
        rallies = [
            r.model_copy(update={"serve": r.serve.model_copy(update={"conf": 0.25})})
            if r.id in rally_ids
            else r
            for r in game.rallies
        ]
        games.append(game.model_copy(update={"rallies": rallies}))
    return log.model_copy(update={"games": games})


def test_each_serve_counts_for_the_half_its_team_stands_in():
    """Team A stands near: p1's serve is near and p3's are far. The run switches p3 and p4 in
    the middle of the game, so one far serve is wrong."""
    gold = rally_labels(
        V1, [at(10, 18, "p1"), at(20, 28, "p3"), at(30, 38, "p3"), at(40, 48, "p3")]
    )
    run = event_log(V1, [at(10, 18, "p1"), at(20, 28, "p3"), at(30, 38, "p3"), at(40, 48, "p4")])
    players = formations((10, "near"), (20, "far"), (30, "far"), (40, "far"))
    rows = score_partners(eval_set(video(1, run=run, rallies=gold, players=players)))
    assert table(rows) == {NEAR: (1, 1), FAR: (pytest.approx(2 / 3), 3)}


def test_a_swap_that_lasts_the_whole_game_isnt_an_error():
    """The run calls gold's p1 p2 and gold's p2 p1 for the whole game."""
    gold = rally_labels(V1, [at(10, 18, "p1"), at(20, 28, "p2"), at(30, 38, "p1")])
    run = event_log(V1, [at(10, 18, "p2"), at(20, 28, "p1"), at(30, 38, "p2")])
    players = formations((10, "near"), (20, "near"), (30, "near"))
    rows = score_partners(eval_set(video(1, run=run, rallies=gold, players=players)))
    assert table(rows)[NEAR] == (1, 3)


def test_ids_pair_with_gold_people_per_game():
    """The run swaps p1 and p2 in the first game only. Each game pairs on its own."""
    gold = rally_labels(
        V1, [at(10, 18, "p1"), at(20, 28, "p2")], [at(110, 118, "p1"), at(120, 128, "p2")]
    )
    run = event_log(
        V1, [at(10, 18, "p2"), at(20, 28, "p1")], [at(110, 118, "p1"), at(120, 128, "p2")]
    )
    players = formations((10, "near"), (20, "near"), (110, "near"), (120, "near"))
    rows = score_partners(eval_set(video(1, run=run, rallies=gold, players=players)))
    assert table(rows)[NEAR] == (1, 4)


def test_the_pairing_follows_the_majority_of_named_serves():
    """Three serves say the run swapped p1 and p2, and one that it didn't."""
    gold = rally_labels(
        V1, [at(t, t + 8, s) for t, s in [(10, "p1"), (20, "p1"), (30, "p2"), (40, "p1")]]
    )
    run = event_log(
        V1, [at(t, t + 8, s) for t, s in [(10, "p2"), (20, "p2"), (30, "p1"), (40, "p1")]]
    )
    pairs = list(zip(gold.games[0].rallies, run.games[0].rallies, strict=True))
    paired = pair_ids(pairs)
    assert paired["p2"] == "p1"
    assert paired["p1"] == "p2"
    assert paired["p3"] == "p3"


def test_the_recordings_team_choice_doesnt_change_these_rows():
    """The run swaps the teams for the whole recording. These rows pair people per game, so they
    are the same with and without the choice the serve-state rows take."""
    gold = rally_labels(V1, [at(10, 18, "p1"), at(20, 28, "p2"), at(30, 38, "p3")])
    run = event_log(V1, [at(10, 18, "p3"), at(20, 28, "p3"), at(30, 38, "p1")])
    players = formations((10, "near"), (20, "near"), (30, "far"))
    es = eval_set(video(1, run=run, rallies=gold, players=players))
    assert rally_games(es)[0].teams.swapped
    rows = score_partners(es)
    assert table(rows) == {NEAR: (0.5, 2), FAR: (1, 1)}
    assert table(rows) == table(score_partners(replace(es, match_teams=False)))


def test_with_no_named_serve_every_id_pairs_with_itself():
    assert pair_ids([]) == {"p1": "p1", "p2": "p2", "p3": "p3", "p4": "p4"}


def test_an_unknown_server_counts_in_its_share_not_against_accuracy():
    gold = rally_labels(V1, [at(10, 18, "p1"), at(20, 28, "p1"), at(30, 38, "p1")])
    run = unknown(event_log(V1, [at(10, 18, "p1"), at(20, 28, "p2"), at(30, 38, "p1")]), "g1_r2")
    players = formations((10, "near"), (20, "near"), (30, "near"))
    rows = score_partners(eval_set(video(1, run=run, rallies=gold, players=players)))
    metrics = (NEAR, UNKNOWN_NEAR, UNKNOWN_FAR)
    assert table(rows, metrics=metrics) == {
        NEAR: (1, 2),
        UNKNOWN_NEAR: (pytest.approx(1 / 3), 3),
        UNKNOWN_FAR: ("not_measured", "no matched rally with the serving team far"),
    }


def test_unknown_serves_dont_pick_the_pairing():
    """Two unknown serves name p2 for gold's p1, but only the named serve pairs ids."""
    gold = rally_labels(V1, [at(10, 18, "p1"), at(20, 28, "p1"), at(30, 38, "p1")])
    run = unknown(
        event_log(V1, [at(10, 18, "p2"), at(20, 28, "p2"), at(30, 38, "p1")]), "g1_r1", "g1_r2"
    )
    players = formations((10, "near"), (20, "near"), (30, "near"))
    rows = score_partners(eval_set(video(1, run=run, rallies=gold, players=players)))
    assert table(rows)[NEAR] == (1, 1)


def test_a_half_whose_every_server_is_unknown_says_so():
    gold = rally_labels(V1, [at(10, 18, "p1")])
    run = unknown(event_log(V1, [at(10, 18, "p1")]), "g1_r1")
    rows = score_partners(
        eval_set(video(1, run=run, rallies=gold, players=formations((10, "near"))))
    )
    assert table(rows, metrics=(NEAR, UNKNOWN_NEAR)) == {
        NEAR: ("not_measured", "no matched rally with a named server and the serving team near"),
        UNKNOWN_NEAR: (1, 1),
    }


def test_rows_split_by_framing():
    """V1's camera sees all four corners and V2's cuts the near ones."""
    gold = rally_labels(V1, [at(10, 18, "p1"), at(20, 28, "p1")])
    whole = video(
        1,
        run=event_log(V1, [at(10, 18, "p1"), at(20, 28, "p1")]),
        rallies=gold,
        players=formations((10, "near"), (20, "near")),
        camera=ALL_CORNERS,
    )
    gold2 = rally_labels(V2, [at(10, 18, "p1"), at(20, 28, "p2"), at(30, 38, "p1")])
    cut = video(
        2,
        run=unknown(event_log(V2, [at(10, 18, "p1"), at(20, 28, "p1"), at(30, 38, "p1")]), "g1_r3"),
        rallies=gold2,
        players=formations((10, "near"), (20, "near"), (30, "near")),
        camera=CORNERS_CUT,
    )
    rows = score_partners(eval_set(whole, cut))
    metrics = (
        "partner_identity_near_all_corners",
        "partner_identity_near_corners_cut",
        "unknown_server_near_all_corners",
        "unknown_server_near_corners_cut",
    )
    assert table(rows, metrics=metrics) == {
        "partner_identity_near_all_corners": (1, 2),
        "partner_identity_near_corners_cut": (0.5, 2),
        "unknown_server_near_all_corners": (0, 2),
        "unknown_server_near_corners_cut": (pytest.approx(1 / 3), 3),
    }
    assert table(rows, "dtl_low", metrics=metrics)["partner_identity_near_corners_cut"] == (0.5, 2)


def test_a_framing_with_no_game_is_not_measured():
    gold = rally_labels(V1, [at(10, 18, "p1")])
    v = video(
        1,
        run=event_log(V1, [at(10, 18, "p1")]),
        rallies=gold,
        players=formations((10, "near")),
        camera=ALL_CORNERS,
    )
    rows = score_partners(eval_set(v))
    assert table(rows, metrics=("partner_identity_far_corners_cut",)) == {
        "partner_identity_far_corners_cut": (
            "not_measured",
            "no such gold game has a calibration with the framing corners_cut",
        )
    }


def test_a_video_with_no_calibration_is_left_out_of_the_framing_rows_with_a_note():
    gold = rally_labels(V1, [at(10, 18, "p1")])
    v = video(
        1, run=event_log(V1, [at(10, 18, "p1")]), rallies=gold, players=formations((10, "near"))
    )
    es = eval_set(v)
    rows = score_partners(es)
    assert table(rows)[NEAR] == (1, 1)
    assert table(rows, metrics=("partner_identity_near_all_corners",)) == {
        "partner_identity_near_all_corners": (
            "not_measured",
            "no such gold game has a calibration with the framing all_corners",
        )
    }
    assert partner_notes(es) == [
        f"{V1}: the run names no calibration, so the framing rows of partner identity leave it out."
    ]


def test_the_half_is_set_per_game_so_an_end_switch_moves_a_team():
    """Team A stands near in the first game and far in the second, after the teams switch."""
    gold = rally_labels(V1, [at(10, 18, "p1"), at(20, 28, "p3")], [at(110, 118, "p1")])
    run = event_log(V1, [at(10, 18, "p1"), at(20, 28, "p3")], [at(110, 118, "p1")])
    players = formations((10, "near"), (20, "far"), (110, "far"))
    rows = score_partners(eval_set(video(1, run=run, rallies=gold, players=players)))
    assert table(rows) == {NEAR: (1, 1), FAR: (1, 2)}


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
    es = eval_set(video(1, run=run, rallies=gold, players=players, camera=ALL_CORNERS))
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
    with_players = video(
        1, run=run, rallies=gold, players=formations((10, "near")), camera=ALL_CORNERS
    )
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
    run = event_log(V1, [at(10.2, 18, "p1"), at(20, 28.3, "p3")])
    players = formations((10, "far"), (20, "near"))
    rows = score_partners(eval_set(video(1, run=run, events=gold, players=players)))
    assert table(rows) == {NEAR: (1, 1), FAR: (1, 1)}


def test_rallies_pair_by_serve_time_whatever_their_ends():
    """Gold starts the first rally 0.9 s late, and the run ends the second 9 s late, with an unknown
    server. The run's third serve is 4 s from gold's, so it is left out."""
    gold = rally_labels(V1, [at(10.9, 18, "p1"), at(20, 28, "p1"), at(40, 48, "p1")])
    run = unknown(event_log(V1, [at(10, 18, "p1"), at(20, 37, "p1"), at(44, 48, "p2")]), "g1_r2")
    players = formations((10.9, "near"), (20, "near"), (40, "near"))
    rows = score_partners(eval_set(video(1, run=run, rallies=gold, players=players)))
    assert table(rows, metrics=(NEAR, UNKNOWN_NEAR)) == {NEAR: (1, 1), UNKNOWN_NEAR: (0.5, 2)}


def test_no_players_parquet_anywhere_is_not_run():
    gold = rally_labels(V1, [at(10, 18)])
    rows = score_partners(eval_set(video(1, run=event_log(V1, [at(10, 18)]), rallies=gold)))
    reason = "the run has no players.parquet"
    assert table(rows) == {NEAR: ("not_run", reason), FAR: ("not_run", reason)}
    assert table(rows, metrics=("unknown_server_far_corners_cut",)) == {
        "unknown_server_far_corners_cut": ("not_run", reason)
    }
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
    gold = rally_labels(V1, [at(10, 18, "p1"), at(20, 28, "p1")])
    low = video(
        1,
        run=event_log(V1, [at(10, 18, "p1"), at(20, 28, "p1")]),
        rallies=gold,
        players=formations((10, "near"), (20, "near")),
    )
    gold2 = rally_labels(V2, [at(10, 18, "p1"), at(20, 28, "p1")])
    diagonal = video(
        2,
        run=event_log(V2, [at(10, 18, "p1"), at(20, 28, "p2")]),
        rallies=gold2,
        players=formations((10, "near"), (20, "near")),
        setup="diagonal",
    )
    rows = score_partners(eval_set(low, diagonal))
    assert table(rows)[NEAR] == (0.75, 4)
    assert table(rows, "dtl_low")[NEAR] == (1, 2)
    assert table(rows, "diagonal")[NEAR] == (0.5, 2)
