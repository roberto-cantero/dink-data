"""bootstrap_ci: a 95% interval that resamples whole games."""

import statistics

import pytest

from dinkdata.eval.bootstrap import RESAMPLES, bootstrap_ci, estimate, mean


def test_a_single_game_gives_a_zero_width_interval():
    assert bootstrap_ci([3.5], mean) == (3.5, 3.5)


def test_two_games_span_their_values():
    # Resampled means of {2, 3} are 2, 2.5 or 3, and a quarter of them are 2 and a quarter 3.
    assert bootstrap_ci([2.0, 3.0], mean) == (2.0, 3.0)


def test_the_interval_contains_the_mean_and_is_inside_the_range():
    games = [1.0, 2.0, 4.0, 8.0, 3.0, 5.0]
    lo, hi = bootstrap_ci(games, mean)
    assert min(games) <= lo < statistics.mean(games) < hi <= max(games)


def test_the_same_seed_gives_the_same_interval_and_another_seed_differs():
    games = [0.1 * i for i in range(20)]
    assert bootstrap_ci(games, mean) == bootstrap_ci(games, mean)
    assert bootstrap_ci(games, mean) != bootstrap_ci(games, mean, seed=1)


def test_each_resample_draws_whole_games():
    """A game is (matched, gold). Recall pools whole games, so a resample never splits one."""
    seen: list[int] = []

    def recall(sample):
        seen.append(len(sample))
        return sum(m for m, _ in sample) / sum(g for _, g in sample)

    lo, hi = bootstrap_ci([(9, 10), (1, 2), (30, 30)], recall)
    assert seen == [3] * RESAMPLES
    assert 0.5 <= lo <= hi <= 1.0


def test_a_resample_with_no_answer_is_skipped():
    def ratio(sample):
        denominator = sum(g for _, g in sample)
        return float("nan") if denominator == 0 else sum(m for m, _ in sample) / denominator

    assert bootstrap_ci([(1, 2), (0, 0)], ratio) == (0.5, 0.5)


def test_no_games_is_an_error():
    with pytest.raises(ValueError, match="no games"):
        bootstrap_ci([], mean)


def test_estimate_widens_the_interval_to_hold_the_full_sample_value():
    """The share of distinct games is 1 on the full sample but under 1 in almost every
    resample, so the percentile interval leaves the value out."""
    games = list(range(20))

    def distinct_share(sample):
        return len(set(sample)) / len(games)

    lo, hi = bootstrap_ci(games, distinct_share)
    assert hi < 1.0
    assert estimate(games, distinct_share) == (1.0, lo, 1.0)


def test_estimate_gives_the_value_and_the_bootstrap_interval():
    assert estimate([2.0, 3.0], mean) == (2.5, 2.0, 3.0)
