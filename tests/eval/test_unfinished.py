"""Which gold games have unfinished event gold (docs/EVAL.md, "Unfinished gold")."""

import pytest

from dinkdata.eval.unfinished import unfinished_games
from tests.stats.logs import bounce, game_log, hit, rally

DONE = rally(hit("p1", 1), bounce(5, 8), end="unexplained", reviewed=True)


def test_a_game_is_finished_when_every_rally_is_reviewed_and_has_a_hit():
    assert unfinished_games(game_log([DONE, DONE], [DONE])) == []


@pytest.mark.parametrize(
    "rally_",
    [
        pytest.param(rally(hit("p1", 1), end="unexplained"), id="unreviewed"),
        pytest.param(rally(end="unexplained", reviewed=True), id="no events"),
        pytest.param(rally(bounce(5, 8), end="unexplained", reviewed=True), id="no hit"),
        pytest.param(rally(hit("p1", 1), end=None, reviewed=True), id="no end reason"),
    ],
)
def test_one_unfinished_rally_makes_only_its_own_game_unfinished(rally_):
    assert unfinished_games(game_log([DONE], [DONE, rally_, DONE], [DONE])) == ["g2"]


def test_a_game_with_no_rallies_is_unfinished():
    assert unfinished_games(game_log([DONE], [])) == ["g2"]
