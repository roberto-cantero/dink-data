"""The stat faults of the smoke test's bucket, and the rows they must give.

Each video's gold is the game in event_faults.py. p1 serves twice, p3 returns twice, all four
land in, 8 ft from the baseline, and nobody makes an error. Nobody saw p1's last shot land, so
p1's winners are unknown and the other three players have 0.

The stats.json of V1 gives p1 2 net errors too many, puts p1's 2 serves in the wrong depth
bucket, counts 1 of p3's 2 returns as in and doesn't ship p2's out errors. It also has a second
game that gold doesn't cover and a third whose gold isn't finished, both full of errors. The
stats.json of V2 is right.
"""

from typing import Any

from dinkdata.stats.compute import compute_stats
from tests.eval.bucket import RUN, V1, V2, Bucket
from tests.eval.event_faults import RALLY
from tests.stats.logs import game_log

FAULTS: dict[tuple[str, str, str], dict[str, Any]] = {
    ("g1", "p1", "net_errors"): {"value": 2},
    ("g1", "p1", "serve_depth"): {"value": {"deep": 2, "medium": 0, "short": 0}},
    ("g1", "p3", "return_in_pct"): {"value": 0.5, "num": 1},
    ("g1", "p2", "out_errors"): {"shipped": False, "reason": "low_conf"},
    ("g2", "p1", "net_errors"): {"value": 9},
    ("g2", "p4", "serve_faults"): {"value": 9},
    ("g3", "p1", "net_errors"): {"value": 9},
    ("g3", "p2", "winners"): {"shipped": False, "reason": "low_conf"},
}


def add_stat_faults(bucket: Bucket) -> None:
    for video_id, games, faults in (
        (V1, ([RALLY, RALLY], [RALLY], [RALLY]), FAULTS),
        (V2, ([RALLY, RALLY],), {}),
    ):
        data = compute_stats(game_log(*games), RUN).model_dump(mode="json", by_alias=True)
        data["video_id"] = video_id
        for s in data["stats"]:
            s.update(faults.get((s["game"], s["subject"], s["stat"]), {}))
        bucket.write_json(f"runs/{RUN}/{video_id}/stats.json", data)


_RIGHT = (1, 1, 1), 1, 1
_ZERO = (0, 0, 0), 0, 0
_BASELINE = {"baseline_off_by_1": _RIGHT, "baseline_mean_error": _ZERO, "beats_baseline": _ZERO}
"""Every other dev count is 0, so the baseline is always right and no stat can beat it."""
_VALUES: list[tuple[str, dict[str, tuple[tuple[float, float, float], float, float]], int, int]] = [
    ("serve_in_pct", {"off_by_1": _RIGHT, "mean_error": _ZERO}, 1, 1),
    ("serve_depth", {"off_by_1": ((0.5, 0, 1), 0, 1), "mean_error": ((1, 0, 2), 2, 0)}, 1, 1),
    ("return_in_pct", {"off_by_1": _RIGHT, "mean_error": ((0.5, 0, 1), 1, 0)}, 1, 1),
    ("return_depth", {"off_by_1": _RIGHT, "mean_error": _ZERO}, 1, 1),
    (
        "net_errors",
        {
            "off_by_1": ((7 / 8, 3 / 4, 1), 3 / 4, 1),
            "mean_error": ((1 / 4, 0, 1 / 2), 1 / 2, 0),
            **_BASELINE,
        },
        4,
        4,
    ),
    ("out_errors", {"off_by_1": _RIGHT, "mean_error": _ZERO, **_BASELINE}, 3, 4),
    ("serve_faults", {"off_by_1": _RIGHT, "mean_error": _ZERO, **_BASELINE}, 4, 4),
    ("winners", {"off_by_1": _RIGHT, "mean_error": _ZERO, **_BASELINE}, 3, 3),
]
"""Stat, then per metric (value, lo, hi) over both games, V1's and V2's value, then their `n`."""
_COVERAGE = [
    ("serve_in_pct", *_RIGHT, 1),
    ("serve_depth", *_RIGHT, 1),
    ("return_in_pct", *_RIGHT, 1),
    ("return_depth", *_RIGHT, 1),
    ("net_errors", *_RIGHT, 4),
    ("out_errors", (7 / 8, 3 / 4, 1), 3 / 4, 1, 4),
    ("serve_faults", *_RIGHT, 4),
    ("winners", *_RIGHT, 3),
    ("landing_map", *_RIGHT, 2),
]

STAT_ROWS = [
    row
    for stage, metric, both, v1, v2, n1, n2 in [
        *(
            ("stats", f"{stat}_{metric}", *numbers, n1, n2)
            for stat, metrics, n1, n2 in _VALUES
            for metric, numbers in metrics.items()
        ),
        *(("coverage", stat, both, v1, v2, n, n) for stat, both, v1, v2, n in _COVERAGE),
    ]
    for row in (
        ("all", stage, metric, *both, n1 + n2, "ok", None),
        ("dtl_low", stage, metric, v1, v1, v1, n1, "ok", None),
        ("diagonal", stage, metric, v2, v2, v2, n2, "ok", None),
    )
]
"""The CSV rows, as test_smoke.py lists them."""

STAT_TABLE = """\
| stats | serve_in_pct_off_by_1 | 1 (1 to 1), n=2 | 1 (1 to 1), n=1 | 1 (1 to 1), n=1 |
| stats | serve_in_pct_mean_error | 0 (0 to 0), n=2 | 0 (0 to 0), n=1 | 0 (0 to 0), n=1 |
| stats | serve_depth_off_by_1 | 0.5 (0 to 1), n=2 | 0 (0 to 0), n=1 | 1 (1 to 1), n=1 |
| stats | serve_depth_mean_error | 1 (0 to 2), n=2 | 2 (2 to 2), n=1 | 0 (0 to 0), n=1 |
| stats | return_in_pct_off_by_1 | 1 (1 to 1), n=2 | 1 (1 to 1), n=1 | 1 (1 to 1), n=1 |
| stats | return_in_pct_mean_error | 0.5 (0 to 1), n=2 | 1 (1 to 1), n=1 | 0 (0 to 0), n=1 |
| stats | return_depth_off_by_1 | 1 (1 to 1), n=2 | 1 (1 to 1), n=1 | 1 (1 to 1), n=1 |
| stats | return_depth_mean_error | 0 (0 to 0), n=2 | 0 (0 to 0), n=1 | 0 (0 to 0), n=1 |
| stats | net_errors_off_by_1 | 0.875 (0.75 to 1), n=8 | 0.75 (0.75 to 0.75), n=4 \
| 1 (1 to 1), n=4 |
| stats | net_errors_mean_error | 0.25 (0 to 0.5), n=8 | 0.5 (0.5 to 0.5), n=4 | 0 (0 to 0), n=4 |
| stats | net_errors_baseline_off_by_1 | 1 (1 to 1), n=8 | 1 (1 to 1), n=4 | 1 (1 to 1), n=4 |
| stats | net_errors_baseline_mean_error | 0 (0 to 0), n=8 | 0 (0 to 0), n=4 | 0 (0 to 0), n=4 |
| stats | net_errors_beats_baseline | 0 (0 to 0), n=8 | 0 (0 to 0), n=4 | 0 (0 to 0), n=4 |
| stats | out_errors_off_by_1 | 1 (1 to 1), n=7 | 1 (1 to 1), n=3 | 1 (1 to 1), n=4 |
| stats | out_errors_mean_error | 0 (0 to 0), n=7 | 0 (0 to 0), n=3 | 0 (0 to 0), n=4 |
| stats | out_errors_baseline_off_by_1 | 1 (1 to 1), n=7 | 1 (1 to 1), n=3 | 1 (1 to 1), n=4 |
| stats | out_errors_baseline_mean_error | 0 (0 to 0), n=7 | 0 (0 to 0), n=3 | 0 (0 to 0), n=4 |
| stats | out_errors_beats_baseline | 0 (0 to 0), n=7 | 0 (0 to 0), n=3 | 0 (0 to 0), n=4 |
| stats | serve_faults_off_by_1 | 1 (1 to 1), n=8 | 1 (1 to 1), n=4 | 1 (1 to 1), n=4 |
| stats | serve_faults_mean_error | 0 (0 to 0), n=8 | 0 (0 to 0), n=4 | 0 (0 to 0), n=4 |
| stats | serve_faults_baseline_off_by_1 | 1 (1 to 1), n=8 | 1 (1 to 1), n=4 | 1 (1 to 1), n=4 |
| stats | serve_faults_baseline_mean_error | 0 (0 to 0), n=8 | 0 (0 to 0), n=4 | 0 (0 to 0), n=4 |
| stats | serve_faults_beats_baseline | 0 (0 to 0), n=8 | 0 (0 to 0), n=4 | 0 (0 to 0), n=4 |
| stats | winners_off_by_1 | 1 (1 to 1), n=6 | 1 (1 to 1), n=3 | 1 (1 to 1), n=3 |
| stats | winners_mean_error | 0 (0 to 0), n=6 | 0 (0 to 0), n=3 | 0 (0 to 0), n=3 |
| stats | winners_baseline_off_by_1 | 1 (1 to 1), n=6 | 1 (1 to 1), n=3 | 1 (1 to 1), n=3 |
| stats | winners_baseline_mean_error | 0 (0 to 0), n=6 | 0 (0 to 0), n=3 | 0 (0 to 0), n=3 |
| stats | winners_beats_baseline | 0 (0 to 0), n=6 | 0 (0 to 0), n=3 | 0 (0 to 0), n=3 |
| coverage | serve_in_pct | 1 (1 to 1), n=2 | 1 (1 to 1), n=1 | 1 (1 to 1), n=1 |
| coverage | serve_depth | 1 (1 to 1), n=2 | 1 (1 to 1), n=1 | 1 (1 to 1), n=1 |
| coverage | return_in_pct | 1 (1 to 1), n=2 | 1 (1 to 1), n=1 | 1 (1 to 1), n=1 |
| coverage | return_depth | 1 (1 to 1), n=2 | 1 (1 to 1), n=1 | 1 (1 to 1), n=1 |
| coverage | net_errors | 1 (1 to 1), n=8 | 1 (1 to 1), n=4 | 1 (1 to 1), n=4 |
| coverage | out_errors | 0.875 (0.75 to 1), n=8 | 0.75 (0.75 to 0.75), n=4 | 1 (1 to 1), n=4 |
| coverage | serve_faults | 1 (1 to 1), n=8 | 1 (1 to 1), n=4 | 1 (1 to 1), n=4 |
| coverage | winners | 1 (1 to 1), n=6 | 1 (1 to 1), n=3 | 1 (1 to 1), n=3 |
| coverage | landing_map | 1 (1 to 1), n=4 | 1 (1 to 1), n=2 | 1 (1 to 1), n=2 |
"""
