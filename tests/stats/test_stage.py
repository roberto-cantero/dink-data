"""The stats stage of `dink run`: the final events.json in, stats.json out."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from dinkdata.contracts.common import dump, load, team_of
from dinkdata.contracts.players import KEYPOINTS, PlayerRow, players_table, write_players
from dinkdata.contracts.stats import Stats
from dinkdata.court.framing import framing
from dinkdata.stats.compute import compute_stats
from dinkdata.stats.serve_ends import ServeView
from dinkdata.stats.stage import run_stats
from tests.court.cameras import SETUPS, looking_at
from tests.stats.logs import bounce, game_log, hit, rally, stat

ALL_CORNERS = looking_at(**SETUPS["dtl_low"])
CORNERS_CUT = looking_at(10.0, 46.0, 5.0, (10.0, 20.0))
"""A camera close behind the near baseline, whose near corners fall below the frame."""
SERVES = [
    rally(hit("p1", 1), bounce(5, 8), end="double_bounce"),
    rally(
        hit("p3", 1), bounce(15, 36), end="double_bounce", server="p3", receiver="p1", winner="B"
    ),
]


def quiet(_: str) -> None:
    pass


def write_feet(path: Path, log, *, near: str) -> None:
    """players.parquet with every player standing still, team `near` at the near end."""
    rows = [
        PlayerRow(
            frame=r.start_frame + 3 * k,
            t=r.start_t + 0.1 * k,
            player_id=p,
            track_id=n,
            team=team_of(p),
            box=(100.0 * n, 100.0, 100.0 * n + 50, 300.0),
            keypoints=[(0.0, 0.0, 0.0)] * KEYPOINTS,
            foot_court=(10.0, 40.0 if team_of(p) == near else 4.0),
            estimated_foot=False,
            conf=0.9,
            foot_conf=0.9,
        )
        for g in log.games
        for r in g.rallies
        for k in range(20)
        for n, p in enumerate(("p1", "p2", "p3", "p4"), start=1)
    ]
    write_players(players_table(rows), path)


def stats_of(tmp_path, camera, near: str | None, said: list[str] | None = None) -> Stats:
    """The stage's stats for `SERVES`. Without `near` there is no players.parquet."""
    log = game_log(SERVES)
    dump(log, tmp_path / "events.json")
    if near is not None:
        write_feet(tmp_path / "players.parquet", log, near=near)
    return run_stats(
        tmp_path / "events.json",
        tmp_path / "stats.json",
        run_id="r1",
        camera=camera,
        players=tmp_path / "players.parquet",
        log=quiet if said is None else said.append,
    )


@pytest.mark.parametrize(("near", "keeps", "loses"), [("A", "p3", "p1"), ("B", "p1", "p3")])
def test_with_corners_cut_only_the_far_team_keeps_its_serve_stats(tmp_path, near, keeps, loses):
    assert framing(CORNERS_CUT) == "corners_cut"
    said: list[str] = []
    stats = stats_of(tmp_path, CORNERS_CUT, near, said)
    assert stat(stats, "serve_in_pct", keeps).shipped
    assert stat(stats, "serve_in_pct", loses).reason == "low_attribution_conf"
    assert load(Stats, tmp_path / "stats.json") == stats
    assert [line for line in said if "gets no serve stats" in line] == [
        f"stats: g1 team {near} gets no serve stats, from an end it plays from "
        "with framing corners_cut"
    ]


def test_neither_team_gets_serve_stats_with_all_corners_in_frame(tmp_path):
    stats = stats_of(tmp_path, ALL_CORNERS, "A")
    for player in ("p1", "p2", "p3", "p4"):
        for name in ("serve_in_pct", "serve_depth", "serve_faults"):
            assert stat(stats, name, player).reason == "low_attribution_conf"
    without_rule = compute_stats(game_log(SERVES), "r1")
    for name in ("return_in_pct", "return_depth", "net_errors", "out_errors", "winners"):
        assert stat(stats, name, "p1") == stat(without_rule, name, "p1")


@pytest.mark.parametrize("camera", [CORNERS_CUT, ALL_CORNERS])
def test_without_players_parquet_no_end_is_known(tmp_path, camera):
    stats = stats_of(tmp_path, camera, None)
    assert not stat(stats, "serve_in_pct", "p1").shipped
    assert not stat(stats, "serve_in_pct", "p3").shipped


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
    run_stats(
        tmp_path / "events.json",
        tmp_path / "stats.json",
        run_id="r1",
        camera=ALL_CORNERS,
        players=tmp_path / "players.parquet",
        log=quiet,
    )
    assert load(Stats, tmp_path / "stats.json") == compute_stats(
        log, "r1", ServeView("all_corners", {})
    )


def test_an_invalid_game_log_fails_the_stage(tmp_path):
    (tmp_path / "events.json").write_text("{}")
    with pytest.raises(ValidationError):
        run_stats(
            tmp_path / "events.json",
            tmp_path / "stats.json",
            run_id="r1",
            camera=ALL_CORNERS,
            players=tmp_path / "players.parquet",
            log=quiet,
        )
    assert not (tmp_path / "stats.json").exists()
