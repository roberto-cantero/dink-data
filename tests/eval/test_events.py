"""Matching events, and the events and attribution rows."""

import itertools
import random

import pytest

from dinkdata.contracts.events import Hit, Net
from dinkdata.eval.events import match_events, score_attribution, score_events
from dinkdata.eval.missed import missed_notes
from tests.eval.event_logs import camera as make_camera
from tests.eval.event_logs import edited, eval_set, late, studio_gold, team_swapped, video
from tests.stats.logs import bounce, game_log, hit, net, rally


def a_hit(frame: int, player="p1") -> Hit:
    # t is made up and never agrees with frame / 30, so only the frame can match.
    return Hit.model_validate(
        {"id": f"h{frame}", "type": "hit", "frame": frame, "t": 7.0, "conf": 1.0}
        | {"player": player, "shot_index": 1, "volley": False}
    )


def a_net(frame: int) -> Net:
    return Net.model_validate(
        {"id": f"n{frame}", "type": "net", "frame": frame, "t": 7.0, "conf": 1.0}
    )


def frames(pairs) -> list[tuple[int, int]]:
    return [(g.frame, r.frame) for g, r in pairs]


@pytest.mark.parametrize("gap", [-2, 0, 2])
def test_a_gap_of_up_to_2_frames_matches(gap):
    assert frames(match_events([a_hit(100)], [a_hit(100 + gap)])) == [(100, 100 + gap)]


@pytest.mark.parametrize("gap", [-3, 3])
def test_a_3_frame_gap_does_not_match(gap):
    assert match_events([a_hit(100)], [a_hit(100 + gap)]) == []


def test_the_nearer_of_two_candidates_matches_and_the_other_stays_free():
    assert frames(match_events([a_hit(100)], [a_hit(98), a_hit(101)])) == [(100, 101)]


def test_more_pairs_beat_a_smaller_gap():
    # 102 is exactly on a gold hit, but pairing them leaves 100 and 104 alone.
    assert frames(match_events([a_hit(100), a_hit(102)], [a_hit(102), a_hit(104)])) == [
        (100, 102),
        (102, 104),
    ]


def test_types_never_match_each_other():
    pairs = match_events([a_hit(100), a_net(101)], [a_net(100)])
    assert [(g.type, g.frame, r.frame) for g, r in pairs] == [("net", 101, 100)]


def test_input_order_does_not_matter_and_empty_lists_give_no_pairs():
    assert frames(match_events([a_hit(200), a_hit(100)], [a_hit(201), a_hit(100)])) == [
        (100, 100),
        (200, 201),
    ]
    assert match_events([], [a_hit(1)]) == match_events([a_hit(1)], []) == []


def test_matching_is_optimal_against_brute_force():
    rng = random.Random(0)
    for _ in range(200):
        gold = [a_hit(f) for f in rng.sample(range(12), rng.randint(1, 5))]
        run = [a_hit(f) for f in rng.sample(range(12), 5)]
        tried = [
            [abs(g.frame - r.frame) for g, r in zip(gold, chosen, strict=True)]
            for chosen in itertools.permutations(run, len(gold))
        ]
        kept = [[gap for gap in gaps if gap <= 2] for gaps in tried]
        best = min((-len(gaps), sum(gaps)) for gaps in kept)
        gaps = [abs(g - r) for g, r in frames(match_events(gold, run))]
        assert (-len(gaps), sum(gaps)) == best


# The rows. Event ids run e1, e2, ... through each log.

RALLY = rally(hit("p1", 1), bounce(5, 8), hit("p3", 2), bounce(5, 36), hit("p1", 3), net())
"""3 hits, 2 bounces and a net event. In the first rally the hits are e1, e3 and e5."""


def values(rows) -> dict[tuple[str, str], tuple]:
    return {(r.setup, r.metric): (r.value, r.n, r.status) for r in rows}


def test_precision_recall_and_f1_per_type():
    cam = make_camera()
    truth = game_log([RALLY, RALLY])
    # e1 is missed and e3 is 3 frames late, so 4 of 6 gold hits match and 4 of 5 run hits.
    run = edited(truth, {"e3": late(truth, "e3", 3)}, drop=["e1", "e6"])
    got = values(score_events(eval_set(video(1, studio_gold(truth, cam), run, cam))))
    for setup in ("all", "dtl_high"):
        assert got[setup, "hit_precision"] == (4 / 5, 5, "ok")
        assert got[setup, "hit_recall"] == (4 / 6, 6, "ok")
        assert got[setup, "hit_f1"] == (8 / 11, 7, "ok")
        assert got[setup, "bounce_f1"] == (1.0, 4, "ok")
        assert got[setup, "net_precision"] == (1.0, 1, "ok")
        assert got[setup, "net_recall"] == (0.5, 2, "ok")
        assert got[setup, "outside_gold_games"] == (0.0, 1, "ok")


def test_run_events_outside_every_gold_game_are_left_out_and_counted():
    run = game_log([RALLY], [RALLY, RALLY])
    gold = edited(run, games=run.model_dump(mode="json", by_alias=True)["games"][:1])
    got = values(score_events(eval_set(video(1, gold, run))))
    assert got["all", "hit_precision"] == (1.0, 3, "ok")
    assert got["all", "outside_gold_games"] == (12.0, 1, "ok")


def at_the_edge(gap: int):
    """Gold starts its game on the first serve, and the run hits that serve `gap` frames early."""
    log = game_log([RALLY])
    data = log.model_dump(mode="json", by_alias=True)["games"]
    serve = data[0]["rallies"][0]["events"][0]
    start = {"start_frame": serve["frame"], "start_t": serve["t"]}
    data[0] |= start
    data[0]["rallies"][0] |= start
    early = {"frame": serve["frame"] - gap, "t": serve["t"] - 0.04 * gap}
    return edited(log, games=data), edited(log, {"e1": early})


def test_a_first_serve_1_frame_before_the_gold_game_still_matches():
    gold, run = at_the_edge(1)
    es = eval_set(video(1, gold, run))
    got = values(score_events(es))
    assert got["all", "hit_recall"] == (1.0, 3, "ok")
    assert got["all", "hit_precision"] == (1.0, 3, "ok")
    assert got["all", "outside_gold_games"] == (0.0, 1, "ok")
    assert values(score_attribution(es))["all", "hitter_accuracy"] == (1.0, 3, "ok")


def test_a_first_serve_3_frames_before_the_gold_game_is_missed_and_outside():
    gold, run = at_the_edge(3)
    got = values(score_events(eval_set(video(1, gold, run))))
    assert got["all", "hit_recall"] == (2 / 3, 3, "ok")
    assert got["all", "hit_precision"] == (1.0, 2, "ok")
    assert got["all", "outside_gold_games"] == (1.0, 1, "ok")


def test_a_gold_video_without_events_json_is_all_missed():
    log = game_log([RALLY])
    got = values(score_events(eval_set(video(1, log, log), video(2, log, None, setup="diagonal"))))
    assert got["all", "hit_recall"] == (0.5, 6, "ok")
    assert got["all", "hit_f1"] == (2 / 3, 6, "ok")
    assert got["all", "hit_precision"] == (1.0, 3, "ok")
    assert got["diagonal", "hit_recall"] == (0.0, 3, "ok")
    assert got["diagonal", "hit_precision"] == (None, 0, "not_measured")


def test_the_interval_resamples_games():
    log = game_log([RALLY], [RALLY])
    run = edited(log, drop=["e7", "e9", "e11"])
    rows = score_events(eval_set(video(1, log, run)))
    recall = next(r for r in rows if (r.setup, r.metric) == ("all", "hit_recall"))
    assert (recall.value, recall.lo, recall.hi, recall.n) == (0.5, 0.0, 1.0, 6)


def test_an_event_type_nobody_saw_is_not_measured():
    log = game_log([rally(hit("p1", 1), bounce(5, 8))])
    rows = score_events(eval_set(video(1, log, log)))
    row = next(r for r in rows if (r.setup, r.metric) == ("all", "net_recall"))
    assert (row.status, row.reason) == ("not_measured", "gold has no net events")


def test_no_events_json_on_any_video_is_not_run():
    es = eval_set(video(1, game_log([RALLY]), None))
    rows = score_events(es) + score_attribution(es)
    assert len(rows) == 11
    assert {(r.setup, r.status, r.reason) for r in rows} == {
        ("all", "not_run", "the run has no events.json")
    }


def test_no_event_gold_is_not_measured():
    es = eval_set(video(1, None, game_log([RALLY])))
    rows = score_events(es) + score_attribution(es)
    assert len(rows) == 11
    assert {(r.setup, r.status, r.reason) for r in rows} == {
        ("all", "not_measured", "no video has full-event gold")
    }


def test_hitter_accuracy_is_over_matched_hits_with_a_known_gold_hitter():
    truth = game_log([RALLY, RALLY, RALLY])
    gold = edited(truth, {"e1": {"player": None}})
    # Of 9 hits, e1 has no gold hitter and e3 isn't matched. e5 is wrong and e7 is null.
    run = edited(truth, {"e5": {"player": "p2"}, "e7": {"player": None}}, drop=["e3"])
    got = values(score_attribution(eval_set(video(1, gold, run), video(2, gold, None))))
    assert got == {
        ("all", "hitter_accuracy"): (5 / 7, 7, "ok"),
        ("dtl_high", "hitter_accuracy"): (5 / 7, 7, "ok"),
    }


def test_hitters_are_judged_after_the_recordings_team_swap():
    # The run swaps the teams for the whole recording. It also calls e5's hitter the partner,
    # and doesn't know e7's.
    gold = game_log([RALLY, RALLY])
    run = edited(team_swapped(gold), {"e5": {"player": "p4"}, "e7": {"player": None}})
    got = values(score_attribution(eval_set(video(1, gold, run))))
    assert got[("all", "hitter_accuracy")] == (pytest.approx(4 / 6), 6, "ok")


def test_a_team_flip_partway_through_counts_against_the_hitters():
    gold = game_log([RALLY, RALLY, RALLY])
    run = team_swapped(gold, ["g1_r3"])
    got = values(score_attribution(eval_set(video(1, gold, run))))
    assert got[("all", "hitter_accuracy")] == (pytest.approx(6 / 9), 9, "ok")


# Unfinished gold games


def test_run_events_inside_an_unfinished_game_are_dropped():
    run = game_log([RALLY], [RALLY, RALLY], [RALLY])
    # Nobody has labelled g2_r2, so its gold has no events. Gold doesn't cover g3 at all.
    unlabelled = [e.id for e in run.games[1].rallies[1].events]
    games = edited(run, drop=unlabelled).model_dump(mode="json", by_alias=True)["games"]
    es = eval_set(video(1, edited(run, games=games[:2]), run, unreviewed=["g2_r2"]))
    got = values(score_events(es))
    for kind, n in (("hit", 3), ("bounce", 2), ("net", 1)):
        for metric in ("precision", "recall", "f1"):
            assert got["all", f"{kind}_{metric}"] == (1.0, n, "ok")
    assert got["all", "outside_gold_games"] == (6.0, 1, "ok")
    assert values(score_attribution(es))["all", "hitter_accuracy"] == (1.0, 3, "ok")


@pytest.mark.parametrize("finished", ["g1", "g2"])
def test_an_event_just_over_the_edge_into_an_unfinished_game_still_matches(finished):
    # The games touch at the finished game's last or first event, and the run puts that event
    # 1 frame inside the unfinished game.
    log = game_log([RALLY], [RALLY])
    data = log.model_dump(mode="json", by_alias=True)["games"]
    first, second = data
    if finished == "g1":
        edge, over = first["rallies"][0]["events"][-1], 1
    else:
        edge, over = second["rallies"][0]["events"][0], -1
    at = {"frame": edge["frame"], "t": edge["t"]}
    ends = {"end_frame": at["frame"], "end_t": at["t"]}
    starts = {"start_frame": at["frame"], "start_t": at["t"]}
    first |= ends
    second |= starts
    if finished == "g1":
        first["rallies"][0] |= ends
    else:
        second["rallies"][0] |= starts
    gold = edited(log, games=data)
    run = edited(log, {edge["id"]: {"frame": at["frame"] + over, "t": at["t"] + 0.04 * over}})
    left_out = {"g1": "g2_r1", "g2": "g1_r1"}[finished]
    got = values(score_events(eval_set(video(1, gold, run, unreviewed=[left_out]))))
    for metric in ("hit_recall", "hit_precision"):
        assert got["all", metric] == (1.0, 3, "ok")
    for metric in ("net_recall", "net_precision"):
        assert got["all", metric] == (1.0, 1, "ok")
    assert got["all", "outside_gold_games"] == (0.0, 1, "ok")


def test_a_video_with_no_finished_game_is_left_out():
    log = game_log([RALLY])
    run = game_log([RALLY], [RALLY])
    es = eval_set(
        video(1, log, log),
        video(2, log, run, setup="diagonal", unreviewed=["g1_r1"]),
        video(3, log, None, setup="diagonal", unreviewed=["g1_r1"]),
    )
    got = values(score_events(es))
    assert got["all", "hit_recall"] == (1.0, 3, "ok")
    assert got["all", "outside_gold_games"] == (0.0, 1, "ok")
    assert {setup for setup, _ in got} == {"all", "dtl_high"}
    assert missed_notes(es) == []


def test_no_finished_gold_game_is_not_measured():
    log = game_log([RALLY])
    es = eval_set(video(1, log, log, unreviewed=["g1_r1"]), video(2, None, log))
    rows = score_events(es) + score_attribution(es)
    assert len(rows) == 11
    assert {(r.setup, r.status, r.reason) for r in rows} == {
        ("all", "not_measured", "no full-event gold game is finished")
    }


def test_the_outside_row_says_when_only_unfinished_videos_have_events_json():
    log = game_log([RALLY])
    rows = score_events(eval_set(video(1, log, None), video(2, log, log, unreviewed=["g1_r1"])))
    (row,) = [r for r in rows if r.metric == "outside_gold_games"]
    reason = "no video with a finished gold game has an events.json"
    assert (row.status, row.reason) == ("not_measured", reason)
