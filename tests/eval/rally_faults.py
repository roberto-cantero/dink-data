"""The rally, serve-state and serve-detection faults of the smoke test's bucket, and the rows
they must give.

Each video's event gold is the game in event_faults.py: rallies at 1 to 9 s and 11 to 19 s,
both served by p1 from the right. The run of V1 gives the first rally to the partner p2 and ends
the second 0.8 s late, so it is missed and extra. Its second game, at 21 to 29 s, is outside
gold. Its third game is inside V1's unfinished gold game, which has no rally gold, so no row
counts it.

V2 also has rally gold from marti. Its first game repeats the event gold game with the first
start 0.6 s late, and full-event gold replaces it. Its second game has three rallies from
101 s. The run of V2 finds the first, puts the second on the wrong side, and finds a rally in
the middle of the third that is too short to match it. That rally starts 3 s after gold's, so
its serve is found within 3 s but not within 0.5 s.
"""

import json

from dinkdata.contracts.game_log import EventLog
from tests.eval.bucket import RUN, V1, V2, Bucket
from tests.eval.rally_logs import at, event_log, rally_labels


def add_rally_faults(bucket: Bucket) -> None:
    """Edit the runs add_event_faults wrote, and replace marti's rally gold of V2."""
    v1 = _read(bucket, V1)
    first, second = v1["games"][0]["rallies"]
    first["serve"]["server"] = "p2"
    second["end_t"] += 0.8
    _write(bucket, V1, v1)

    v2 = _read(bucket, V2)
    extra = event_log(V2, [at(101.3, 108.8, "p3"), at(111, 119, "p3"), at(124, 126, "p4")])
    game = extra.model_dump(mode="json")["games"][0] | {"id": "g2"}
    game["start_frame"] += 5000
    game["end_frame"] += 5000
    for r, rally in enumerate(game["rallies"], start=1):
        rally |= {"id": f"g2_r{r}", "events": []}
        rally["start_frame"] += 5000
        rally["end_frame"] += 5000
    v2["games"].append(game)
    _write(bucket, V2, v2)

    gold = rally_labels(
        V2,
        [at(1.6, 9), at(11, 19)],
        [at(101, 109, "p3"), at(111, 119, "p3", "left"), at(121, 129, "p4")],
    )
    data = gold.model_dump(mode="json", by_alias=True)
    bucket.write_json(f"labels/gold-rallies/{V2}/marti/v1.json", data)


RALLY_NOTE = (
    f"{V1} g3 has no rally gold either, so the rally, serve-state and rally-winner rows "
    "leave it out too."
)


def _read(bucket: Bucket, video_id: str) -> dict:
    return json.loads((bucket.store.root / f"runs/{RUN}/{video_id}/events.json").read_text())


def _write(bucket: Bucket, video_id: str, data: dict) -> None:
    EventLog.model_validate(data)
    bucket.write_json(f"runs/{RUN}/{video_id}/events.json", data)


RALLY_TABLE = """\
| rallies | start_and_end_within_0_5s | 0.714 (0.5 to 1), n=7 | 0.5 (0.5 to 0.5), n=2 \
| 0.8 (0.667 to 1), n=5 |
| rallies | missed_rallies | 2 (0 to 3), n=7 | 1 (1 to 1), n=2 | 1 (0 to 2), n=5 |
| rallies | extra_rallies | 2 (0 to 3), n=7 | 1 (1 to 1), n=2 | 1 (0 to 2), n=5 |
| rallies | outside_gold_games | 1 (0 to 2), n=2 | 1 (1 to 1), n=1 | 0 (0 to 0), n=1 |
| serve_states | server_accuracy | 0.8 (0 to 1), n=5 | 0 (0 to 0), n=1 | 1 (1 to 1), n=4 |
| serve_states | side_accuracy | 0.8 (0.5 to 1), n=5 | 1 (1 to 1), n=1 | 0.75 (0.5 to 1), n=4 |
| serve_states | team_accuracy | 1 (1 to 1), n=5 | 1 (1 to 1), n=1 | 1 (1 to 1), n=4 |
| serve_states | swapped_recordings | 0 (0 to 0), n=2 | 0 (0 to 0), n=1 | 0 (0 to 0), n=1 |
| serve_states | serves_found_within_3s | 1 (1 to 1), n=7 | 1 (1 to 1), n=2 | 1 (1 to 1), n=5 |
| serve_states | serves_correct_within_3s | 1 (1 to 1), n=7 | 1 (1 to 1), n=2 | 1 (1 to 1), n=5 |
| serve_states | serves_found_within_0_5s | 0.857 (0.667 to 1), n=7 | 1 (1 to 1), n=2 \
| 0.8 (0.667 to 1), n=5 |
"""

_VALUES: list[tuple[str, str, tuple[float, float, float], float, tuple[float, float, float]]] = [
    ("rallies", "start_and_end_within_0_5s", (5 / 7, 1 / 2, 1), 1 / 2, (4 / 5, 2 / 3, 1)),
    ("rallies", "missed_rallies", (2, 0, 3), 1, (1, 0, 2)),
    ("rallies", "extra_rallies", (2, 0, 3), 1, (1, 0, 2)),
    ("rallies", "outside_gold_games", (1, 0, 2), 1, (0, 0, 0)),
    ("serve_states", "server_accuracy", (4 / 5, 0, 1), 0, (1, 1, 1)),
    ("serve_states", "side_accuracy", (4 / 5, 1 / 2, 1), 1, (3 / 4, 1 / 2, 1)),
    ("serve_states", "team_accuracy", (1, 1, 1), 1, (1, 1, 1)),
    ("serve_states", "swapped_recordings", (0, 0, 0), 0, (0, 0, 0)),
    ("serve_states", "serves_found_within_3s", (1, 1, 1), 1, (1, 1, 1)),
    ("serve_states", "serves_correct_within_3s", (1, 1, 1), 1, (1, 1, 1)),
    ("serve_states", "serves_found_within_0_5s", (6 / 7, 2 / 3, 1), 1, (4 / 5, 2 / 3, 1)),
]
"""Stage, metric, (value, lo, hi) over both videos, V1's value, then V2's (value, lo, hi)."""
_N = {"rallies": (2, 5), "serve_states": (1, 4)}
"""V1's and V2's `n`: gold rallies, or matched rallies. The outside and swapped rows
count videos, and the serve-detection rows count gold or detected serves."""


_SERVE_DETECTION = (
    "serves_found_within_3s",
    "serves_correct_within_3s",
    "serves_found_within_0_5s",
)


def _n(stage: str, metric: str) -> tuple[int, int]:
    if metric in ("outside_gold_games", "swapped_recordings"):
        return 1, 1
    return _N["rallies"] if metric in _SERVE_DETECTION else _N[stage]


RALLY_ROWS = [
    row
    for stage, metric, both, v1, v2 in _VALUES
    for n1, n2 in [_n(stage, metric)]
    for row in (
        ("all", stage, metric, *both, n1 + n2, "ok", None),
        ("dtl_low", stage, metric, v1, v1, v1, n1, "ok", None),
        ("diagonal", stage, metric, *v2, n2, "ok", None),
    )
]
"""The CSV rows, as test_smoke.py lists them. The extra count's `n` is the run rallies inside
gold games, and the correct row's is the detected serves there. Both happen to equal the gold
rallies here."""
