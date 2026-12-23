"""match_games, match_rallies, match_starts and the gold game spans."""

import itertools
import random
from dataclasses import dataclass

import pytest

from dinkdata.eval.match import (
    TimeSpan,
    match_games,
    match_rallies,
    match_starts,
    split_by_spans,
)


@dataclass
class G:
    id: str
    start_t: float
    end_t: float


def ids(pairs):
    return [(g.id, r.id) for g, r in pairs]


def test_games_pair_by_time_overlap():
    gold = [G("g1", 0, 100), G("g2", 120, 200)]
    run = [G("r1", 5, 98), G("r2", 118, 205)]
    assert ids(match_games(gold, run)) == [("g1", "r1"), ("g2", "r2")]


def test_a_run_game_over_two_gold_games_takes_the_larger_overlap():
    gold = [G("g1", 0, 100), G("g2", 110, 300)]
    run = [G("r1", 50, 250)]
    assert ids(match_games(gold, run)) == [("g2", "r1")]


def test_pairs_are_one_to_one_and_the_largest_overlap_wins_first():
    gold = [G("g1", 0, 100)]
    run = [G("r1", 0, 40), G("r2", 30, 100)]
    assert ids(match_games(gold, run)) == [("g1", "r2")]


def test_games_that_only_touch_or_miss_do_not_pair():
    gold = [G("g1", 0, 100), G("g2", 400, 500)]
    run = [G("r1", 100, 200), G("r2", 600, 700)]
    assert match_games(gold, run) == []


def test_pairs_come_in_gold_order():
    gold = [G("g1", 0, 100), G("g2", 200, 500)]
    run = [G("r1", 0, 100), G("r2", 200, 500)]
    assert ids(match_games(gold, run)) == [("g1", "r1"), ("g2", "r2")]


def test_split_by_spans_keeps_items_whose_middle_is_inside_a_gold_game():
    spans = [TimeSpan(10.0, 100.0), TimeSpan(200.0, 300.0)]
    rallies = [G("a", 9.0, 20.0), G("b", 95.0, 110.0), G("c", 150.0, 160.0), G("d", 250.0, 290.0)]
    inside, outside = split_by_spans(rallies, spans, lambda r: (r.start_t, r.end_t))
    assert [r.id for r in inside] == ["a", "d"]
    assert [r.id for r in outside] == ["b", "c"]


def test_split_by_spans_takes_points_and_includes_the_edges():
    spans = [TimeSpan(10.0, 20.0)]
    inside, outside = split_by_spans([5.0, 10.0, 15.0, 20.0, 25.0], spans, lambda t: (t, t))
    assert inside == [10.0, 15.0, 20.0]
    assert outside == [5.0, 25.0]


def test_with_no_gold_games_everything_is_outside():
    inside, outside = split_by_spans([1.0], [], lambda t: (t, t))
    assert (inside, outside) == ([], [1.0])


@pytest.mark.parametrize(("start", "end"), [(10.0, 20.0), (10.5, 20.5), (9.5, 19.5), (10.4, 19.6)])
def test_rallies_match_when_start_and_end_are_both_within_half_a_second(start, end):
    assert ids(match_rallies([G("g", 10.0, 20.0)], [G("r", start, end)])) == [("g", "r")]


def test_a_rally_whose_start_matches_but_whose_end_does_not_stays_unpaired():
    assert match_rallies([G("g", 10.0, 20.0)], [G("r", 10.0, 21.0)]) == []


def test_a_rally_whose_end_matches_but_whose_start_does_not_stays_unpaired():
    assert match_rallies([G("g", 10.0, 20.0)], [G("r", 9.4, 20.0)]) == []


def test_half_a_second_is_compared_on_the_times_as_written():
    # 125.87 - 125.37 is a hair over 0.5 in floating point.
    assert ids(match_rallies([G("g", 125.37, 135.57)], [G("r", 125.87, 135.07)])) == [("g", "r")]


def test_rally_pairs_are_one_to_one_and_the_nearer_rally_wins():
    gold = [G("g", 10.0, 10.8)]
    run = [G("r1", 9.9, 10.3), G("r2", 10.4, 10.8)]
    assert ids(match_rallies(gold, run)) == [("g", "r2")]


def test_more_rally_pairs_beat_a_smaller_gap():
    # r1 is nearest to g2, but pairing them would leave g1 alone.
    gold = [G("g1", 10.0, 10.6), G("g2", 10.6, 11.2)]
    run = [G("r1", 10.4, 11.0), G("r2", 11.0, 11.6)]
    assert ids(match_rallies(gold, run)) == [("g1", "r1"), ("g2", "r2")]


def test_rally_pairs_come_in_gold_order_whatever_the_input_order():
    gold = [G("g2", 30.0, 40.0), G("g1", 10.0, 20.0)]
    run = [G("r1", 10.1, 20.1), G("r2", 30.2, 39.9)]
    assert ids(match_rallies(gold, run)) == [("g1", "r1"), ("g2", "r2")]
    assert match_rallies([], run) == match_rallies(gold, []) == []


def rallies(rng, prefix, n):
    """n rallies in the first 4 s, in time order, that don't overlap."""
    edges = sorted(rng.uniform(0, 4) for _ in range(2 * n))
    return [G(f"{prefix}{i}", edges[2 * i], edges[2 * i + 1]) for i in range(n)]


def test_rally_matching_is_optimal_against_brute_force():
    rng = random.Random(0)
    for _ in range(200):
        gold, run = rallies(rng, "g", rng.randint(1, 4)), rallies(rng, "r", 4)

        def score(pairs):
            gaps = [abs(g.start_t - r.start_t) + abs(g.end_t - r.end_t) for g, r in pairs]
            return (-len(gaps), round(sum(gaps), 9))

        tried = [
            [(g, r) for g, r in zip(gold, chosen, strict=True) if _close(g, r)]
            for chosen in itertools.permutations(run, len(gold))
        ]
        assert score(match_rallies(gold, run)) == min(score(pairs) for pairs in tried)


def _close(g, r):
    return abs(g.start_t - r.start_t) <= 0.5 and abs(g.end_t - r.end_t) <= 0.5


def test_starts_pair_by_start_time_alone():
    gold = [G("g1", 10.0, 20.0), G("g2", 30.0, 40.0)]
    run = [G("r1", 12.0, 29.0), G("r2", 33.5, 40.0)]
    assert ids(match_starts(gold, run, 3.0)) == [("g1", "r1")]


def test_the_start_gap_includes_its_edge_on_the_times_as_written():
    # 125.87 - 125.37 is a hair over 0.5 in floating point.
    assert ids(match_starts([G("g", 125.37, 135)], [G("r", 125.87, 128)], 0.5)) == [("g", "r")]


def test_more_start_pairs_beat_a_smaller_gap_and_then_the_nearer_start_wins():
    gold = [G("g1", 10.0, 11.0), G("g2", 12.0, 13.0)]
    run = [G("r1", 11.9, 12.5), G("r2", 14.0, 15.0)]
    assert ids(match_starts(gold, run, 3.0)) == [("g1", "r1"), ("g2", "r2")]
    assert ids(match_starts(gold[:1], [G("r1", 8.0, 9.0), G("r2", 10.5, 11.0)], 3.0)) == [
        ("g1", "r2")
    ]


def test_start_matching_is_optimal_against_brute_force():
    rng = random.Random(1)
    for _ in range(200):
        gold, run = rallies(rng, "g", rng.randint(1, 4)), rallies(rng, "r", 4)

        def score(pairs):
            return (-len(pairs), round(sum(abs(g.start_t - r.start_t) for g, r in pairs), 9))

        tried = [
            [(g, r) for g, r in zip(gold, chosen, strict=True) if abs(g.start_t - r.start_t) <= 0.5]
            for chosen in itertools.permutations(run, len(gold))
        ]
        assert score(match_starts(gold, run, 0.5)) == min(score(pairs) for pairs in tried)
