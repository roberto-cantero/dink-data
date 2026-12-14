"""The stats stage of `dink run`: the final events.json in, stats.json out."""

import pytest
from pydantic import ValidationError

from dinkdata.contracts.common import dump, load
from dinkdata.contracts.stats import Stats
from dinkdata.stats.compute import compute_stats
from dinkdata.stats.stage import run_stats
from tests.stats.logs import bounce, game_log, hit, rally


def quiet(_: str) -> None:
    pass


@pytest.mark.parametrize(
    "log",
    [
        game_log([rally(hit("p1", 1), bounce(5, 8), end="double_bounce")], [rally()]),
        game_log([rally(), rally()]),
        game_log(),
    ],
    ids=["with events", "no events", "no games"],
)
def test_stats_json_is_compute_stats_on_the_same_log(tmp_path, log):
    dump(log, tmp_path / "events.json")
    run_stats(tmp_path / "events.json", tmp_path / "stats.json", run_id="r1", log=quiet)
    assert load(Stats, tmp_path / "stats.json") == compute_stats(log, "r1")


def test_an_invalid_game_log_fails_the_stage(tmp_path):
    (tmp_path / "events.json").write_text("{}")
    with pytest.raises(ValidationError):
        run_stats(tmp_path / "events.json", tmp_path / "stats.json", run_id="r1", log=quiet)
    assert not (tmp_path / "stats.json").exists()
