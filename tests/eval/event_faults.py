"""The event faults of the smoke test's bucket, and the rows they must give.

Each video's gold is one game of two rallies: 6 hits, 4 bounces and 2 net events. The run of V1
misses a hit, has one hit 3 frames late and one wrong hitter, moves a bounce 2 ft and flags it
as a close call, calls another bounce out, gives one rally a wrong end reason, and finds a second
game of 6 events that gold doesn't cover. The run of V2 only moves a bounce 1 ft.

V1 also has a third game, where gold has one rally that nobody has labelled. The run finds its 6
events, and no row counts them.
"""

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.game_log import EventLog
from tests.contracts.examples import example
from tests.eval.bucket import C1, C2, RUN, V1, V2, Bucket
from tests.eval.event_logs import edited, late, reviewed, studio_gold
from tests.stats.logs import bounce, game_log, hit, net, rally

RALLY = rally(hit("p1", 1), bounce(5, 8), hit("p3", 2), bounce(5, 36), hit("p1", 3), net(),
              end="unreturned")  # fmt: skip
BOUNCES = ("e2", "e4", "e8", "e10")


def add_event_faults(bucket: Bucket) -> None:
    truth = game_log([RALLY, RALLY])
    called = {e: {"in": True} for e in BOUNCES}
    v1 = {
        "e2": {"court_xy": [5, 10], "in": True, "close_call": True},
        "e3": late(truth, "e3", 3),
        "e4": {"in": False},
        "e5": {"player": "p2"},
    }
    three_games = game_log([RALLY, RALLY], [RALLY], [RALLY])
    run_v1 = edited(three_games, called | v1, drop=["e1"])
    second = run_v1.games[0].rallies[1]
    run_v1.games[0].rallies[1] = second.model_copy(update={"end_reason": "net"})
    run_v2 = edited(truth, called | {"e2": {"court_xy": [5, 9], "in": True}})
    gold = reviewed(studio_gold(truth, CameraCalibration.model_validate(example("camera"))))
    unlabelled = three_games.games[2]
    unlabelled = unlabelled.model_copy(
        update={"rallies": [unlabelled.rallies[0].model_copy(update={"events": []})]}
    )
    gold_v1 = gold.model_copy(update={"games": [*gold.games, unlabelled]})
    _write(bucket, f"labels/gold-events/{V1}/robby/v2.json", V1, gold_v1, None)
    _write(bucket, f"labels/gold-events/{V2}/robby/v1.json", V2, gold, None)
    _write(bucket, f"runs/{RUN}/{V1}/events.json", V1, run_v1, {"id": C1, "version": 2})
    _write(bucket, f"runs/{RUN}/{V2}/events.json", V2, run_v2, {"id": C2, "version": 1})


def _write(bucket: Bucket, path: str, video_id: str, log: EventLog, camera: dict | None) -> None:
    data = log.model_dump(mode="json", by_alias=True) | {"camera": camera}
    data["video"] = log.video.model_dump(mode="json") | {
        "id": video_id,
        "frames": f"videos/{video_id}.frames.parquet",
    }
    bucket.write_json(path, data)


EVENT_TABLE = """\
| events | hit_precision | 0.909 (0.8 to 1), n=11 | 0.8 (0.8 to 0.8), n=5 | 1 (1 to 1), n=6 |
| events | hit_recall | 0.833 (0.667 to 1), n=12 | 0.667 (0.667 to 0.667), n=6 | 1 (1 to 1), n=6 |
| events | hit_f1 | 0.87 (0.727 to 1), n=13 | 0.727 (0.727 to 0.727), n=7 | 1 (1 to 1), n=6 |
| events | bounce_precision | 1 (1 to 1), n=8 | 1 (1 to 1), n=4 | 1 (1 to 1), n=4 |
| events | bounce_recall | 1 (1 to 1), n=8 | 1 (1 to 1), n=4 | 1 (1 to 1), n=4 |
| events | bounce_f1 | 1 (1 to 1), n=8 | 1 (1 to 1), n=4 | 1 (1 to 1), n=4 |
| events | net_precision | 1 (1 to 1), n=4 | 1 (1 to 1), n=2 | 1 (1 to 1), n=2 |
| events | net_recall | 1 (1 to 1), n=4 | 1 (1 to 1), n=2 | 1 (1 to 1), n=2 |
| events | net_f1 | 1 (1 to 1), n=4 | 1 (1 to 1), n=2 | 1 (1 to 1), n=2 |
| events | outside_gold_games | 6 (0 to 12), n=2 | 6 (6 to 6), n=1 | 0 (0 to 0), n=1 |
| events | end_reason_given | 1 (1 to 1), n=4 | 1 (1 to 1), n=2 | 1 (1 to 1), n=2 |
| events | end_reason_accuracy | 0.75 (0.5 to 1), n=4 | 0.5 (0.5 to 0.5), n=2 | 1 (1 to 1), n=2 |
| attribution | hitter_accuracy | 0.9 (0.75 to 1), n=10 \
| 0.75 (0.75 to 0.75), n=4 | 1 (1 to 1), n=6 |
| bounces | position_error_ft | 0.375 (0.25 to 0.5), n=8 | 0.5 (0.5 to 0.5), n=4 \
| 0.25 (0.25 to 0.25), n=4 |
| bounces | in_out_accuracy | 0.875 (0.75 to 1), n=8 | 0.75 (0.75 to 0.75), n=4 | 1 (1 to 1), n=4 |
| bounces | close_call_rate | 0.125 (0 to 0.25), n=8 | 0.25 (0.25 to 0.25), n=4 | 0 (0 to 0), n=4 |
"""

_VALUES: list[tuple[str, str, tuple[float, float, float], float, float, int, int]] = [
    ("events", "hit_precision", (10 / 11, 4 / 5, 1), 4 / 5, 1, 5, 6),
    ("events", "hit_recall", (10 / 12, 4 / 6, 1), 4 / 6, 1, 6, 6),
    ("events", "hit_f1", (20 / 23, 8 / 11, 1), 8 / 11, 1, 7, 6),
    *(
        ("events", f"{kind}_{metric}", (1, 1, 1), 1, 1, n, n)
        for kind, n in (("bounce", 4), ("net", 2))
        for metric in ("precision", "recall", "f1")
    ),
    ("events", "outside_gold_games", (6, 0, 12), 6, 0, 1, 1),
    ("events", "end_reason_given", (1, 1, 1), 1, 1, 2, 2),
    ("events", "end_reason_accuracy", (3 / 4, 1 / 2, 1), 1 / 2, 1, 2, 2),
    ("attribution", "hitter_accuracy", (9 / 10, 3 / 4, 1), 3 / 4, 1, 4, 6),
    ("bounces", "position_error_ft", (3 / 8, 1 / 4, 1 / 2), 1 / 2, 1 / 4, 4, 4),
    ("bounces", "in_out_accuracy", (7 / 8, 3 / 4, 1), 3 / 4, 1, 4, 4),
    ("bounces", "close_call_rate", (1 / 8, 0, 1 / 4), 1 / 4, 0, 4, 4),
]
"""Stage, metric, (value, lo, hi) over both games, then V1's and V2's value, then their `n`."""

EVENT_ROWS = [
    row
    for stage, metric, both, v1, v2, n1, n2 in _VALUES
    for row in (
        ("all", stage, metric, *both, n1 + n2, "ok", None),
        ("dtl_low", stage, metric, v1, v1, v1, n1, "ok", None),
        ("diagonal", stage, metric, v2, v2, v2, n2, "ok", None),
    )
]
"""The CSV rows, as test_smoke.py lists them."""
