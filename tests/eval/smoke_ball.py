"""The ball part of the smoke test: the faults in its bucket, and the exact rows they give.

V2's clip has 4 clicked balls, 2 filled ones and 1 hidden frame. The run puts the clicked balls
0, 6 and 40 px off and misses the last, finds one filled ball 3 px off and misses the other, and
sees a ball on the hidden frame. V4 has 1 clicked ball and no run files, so it counts as missed.
"""

from dinkdata.contracts.ball import BallLabelRow, BallRow
from tests.eval.bucket import C1, V2, V4, Bucket

CLICKED, FILLED, HIDDEN = (True, True), (True, False), (False, False)
V2_FRAMES = [
    (CLICKED, 0.0),
    (CLICKED, 6.0),
    (CLICKED, 40.0),
    (CLICKED, None),
    (FILLED, 3.0),
    (FILLED, None),
    (HIDDEN, 0.0),
]


def add_ball(b: Bucket) -> None:
    b.video(V4, C1, "dtl_low", "dev")
    labels = [label(i, *kind) for i, (kind, _) in enumerate(V2_FRAMES)]
    b.ball_labels(V2, "robby", 1, "dev", labels)
    b.ball_labels(V4, "robby", 1, "dev", [label(0, *CLICKED)])
    b.run_ball(V2, [prediction(i, offset) for i, (_, offset) in enumerate(V2_FRAMES)])


def label(i: int, visible: bool, clicked: bool) -> BallLabelRow:
    x, y = (600.0, 400.0) if visible else (None, None)
    return BallLabelRow(frame=i, t=i / 10, x=x, y=y, visible=visible, clicked=clicked, split="dev")


def prediction(i: int, offset: float | None) -> BallRow:
    x, y = (None, None) if offset is None else (600.0 + offset, 400.0)
    return BallRow(
        frame=i,
        t=i / 10,
        x=x,
        y=y,
        visible=offset is not None,
        conf=0.9,
        interpolated=False,
        peaks=[],
    )


TABLE = """\
| ball | precision_5px | 0.25 (0.25 to 0.25), n=4 | not measured | 0.25 (0.25 to 0.25), n=4 |
| ball | recall_5px | 0.2 (0 to 0.25), n=5 | 0 (0 to 0), n=1 | 0.25 (0.25 to 0.25), n=4 |
| ball | f1_5px | 0.222 (0 to 0.25), n=6 | 0 (0 to 0), n=1 | 0.25 (0.25 to 0.25), n=5 |
| ball | median_error_5px | 0 (0 to 0), n=1 | not measured | 0 (0 to 0), n=1 |
| ball | precision_10px | 0.5 (0.5 to 0.5), n=4 | not measured | 0.5 (0.5 to 0.5), n=4 |
| ball | recall_10px | 0.4 (0 to 0.5), n=5 | 0 (0 to 0), n=1 | 0.5 (0.5 to 0.5), n=4 |
| ball | f1_10px | 0.444 (0 to 0.5), n=6 | 0 (0 to 0), n=1 | 0.5 (0.5 to 0.5), n=5 |
| ball | median_error_10px | 3 (3 to 3), n=2 | not measured | 3 (3 to 3), n=2 |
| ball | precision_20px | 0.5 (0.5 to 0.5), n=4 | not measured | 0.5 (0.5 to 0.5), n=4 |
| ball | recall_20px | 0.4 (0 to 0.5), n=5 | 0 (0 to 0), n=1 | 0.5 (0.5 to 0.5), n=4 |
| ball | f1_20px | 0.444 (0 to 0.5), n=6 | 0 (0 to 0), n=1 | 0.5 (0.5 to 0.5), n=5 |
| ball | median_error_20px | 3 (3 to 3), n=2 | not measured | 3 (3 to 3), n=2 |
| ball | filled_precision_5px | 1 (1 to 1), n=1 |  | 1 (1 to 1), n=1 |
| ball | filled_recall_5px | 0.5 (0.5 to 0.5), n=2 |  | 0.5 (0.5 to 0.5), n=2 |
| ball | filled_f1_5px | 0.667 (0.667 to 0.667), n=2 |  | 0.667 (0.667 to 0.667), n=2 |
| ball | filled_median_error_5px | 3 (3 to 3), n=1 |  | 3 (3 to 3), n=1 |
| ball | filled_precision_10px | 1 (1 to 1), n=1 |  | 1 (1 to 1), n=1 |
| ball | filled_recall_10px | 0.5 (0.5 to 0.5), n=2 |  | 0.5 (0.5 to 0.5), n=2 |
| ball | filled_f1_10px | 0.667 (0.667 to 0.667), n=2 |  | 0.667 (0.667 to 0.667), n=2 |
| ball | filled_median_error_10px | 3 (3 to 3), n=1 |  | 3 (3 to 3), n=1 |
| ball | filled_precision_20px | 1 (1 to 1), n=1 |  | 1 (1 to 1), n=1 |
| ball | filled_recall_20px | 0.5 (0.5 to 0.5), n=2 |  | 0.5 (0.5 to 0.5), n=2 |
| ball | filled_f1_20px | 0.667 (0.667 to 0.667), n=2 |  | 0.667 (0.667 to 0.667), n=2 |
| ball | filled_median_error_20px | 3 (3 to 3), n=1 |  | 3 (3 to 3), n=1 |
"""

REASONS = """\
- ball precision_5px: dtl_low: the run marks no ball on the scored frames
- ball median_error_5px: dtl_low: no prediction is within 5 px
- ball precision_10px: dtl_low: the run marks no ball on the scored frames
- ball median_error_10px: dtl_low: no prediction is within 10 px
- ball precision_20px: dtl_low: the run marks no ball on the scored frames
- ball median_error_20px: dtl_low: no prediction is within 20 px
"""

NOTES = f"- {V4} has ball labels but no ball.parquet in the run. It counts as all missed.\n"


def _ok(setup: str, metric: str, value: float, lo: float, hi: float, n: int) -> tuple:
    return (setup, "ball", metric, value, lo, hi, n, "ok", None)


def _undefined(metric: str, reason: str) -> tuple:
    return ("dtl_low", "ball", metric, None, None, None, 0, "not_measured", f"dtl_low: {reason}")


def _clicked(radius: int, share: float, recall: float, f1: float, error: float, n: int) -> list:
    """`share` is V2's precision, recall and F1, which are equal because it has 4 balls and 4
    predictions. `recall` and `f1` are over V2 and V4."""
    p, r, f, m = (f"{name}_{radius}px" for name in ("precision", "recall", "f1", "median_error"))
    return [
        _ok("all", p, share, share, share, 4),
        _undefined(p, "the run marks no ball on the scored frames"),
        _ok("diagonal", p, share, share, share, 4),
        _ok("all", r, recall, 0.0, share, 5),
        _ok("dtl_low", r, 0.0, 0.0, 0.0, 1),
        _ok("diagonal", r, share, share, share, 4),
        _ok("all", f, f1, 0.0, share, 6),
        _ok("dtl_low", f, 0.0, 0.0, 0.0, 1),
        _ok("diagonal", f, share, share, share, 5),
        _ok("all", m, error, error, error, n),
        _undefined(m, f"no prediction is within {radius} px"),
        _ok("diagonal", m, error, error, error, n),
    ]


CSV_ROWS = [
    *_clicked(5, 0.25, 1 / 5, 2 / 9, 0.0, 1),
    *_clicked(10, 0.5, 2 / 5, 4 / 9, 3.0, 2),
    *_clicked(20, 0.5, 2 / 5, 4 / 9, 3.0, 2),
    *(
        _ok(setup, f"filled_{name}_{radius}px", value, value, value, n)
        for radius in (5, 10, 20)
        for name, value, n in (
            ("precision", 1.0, 1),
            ("recall", 0.5, 2),
            ("f1", 2 / 3, 2),
            ("median_error", 3.0, 1),
        )
        for setup in ("all", "diagonal")
    ),
]
