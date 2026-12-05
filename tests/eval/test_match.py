"""match_games and the gold game spans."""

from dataclasses import dataclass

from dinkdata.eval.match import TimeSpan, match_games, split_by_spans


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
