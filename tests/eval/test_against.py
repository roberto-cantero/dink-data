"""compare: the verdict on two evals' rows (docs/EVAL.md, "Comparing two runs")."""

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.eval.against import compare
from dinkdata.eval.events import METRICS as EVENT_METRICS
from dinkdata.eval.events import score_events
from dinkdata.eval.load import EvalSet
from dinkdata.eval.metrics import Metric
from tests.eval.event_logs import edited, eval_set, video
from tests.stats.logs import game_log, hit, rally

WHEN = datetime(2026, 12, 5, 10, tzinfo=UTC)
METRICS = [
    Metric("events", "recall_hit", better="higher", gold=("gold-events",)),
    Metric("bounces", "position_error_ft", better="lower", gold=("gold-events",)),
    Metric("bounces", "close_call_rate", better="information", gold=()),
]
# Ten gold games: 5 on dtl_low, 3 on diagonal and 2 on dtl_high.
SETUP_OF = {
    **{f"v_low{i}": "dtl_low" for i in range(5)},
    **{f"v_dia{i}": "diagonal" for i in range(3)},
    **{f"v_high{i}": "dtl_high" for i in range(2)},
}
GOLD = "; ".join(f"{v} gold-events robby v1" for v in SETUP_OF)


def rows(
    run_id: str,
    values: dict[str, tuple[float, float, float]],
    metric: tuple[str, str] = ("events", "recall_hit"),
    *,
    split: str = "dev",
    n: int = 400,
    gold: str = GOLD,
) -> list[EvalRow]:
    """One metric's rows from {setup: (lo, value, hi)}."""
    es = EvalSet(run_id=run_id, split=split, videos=[], evaluated_at=WHEN)  # type: ignore[arg-type]
    return [
        es.row(*metric, setup, value=v, lo=lo, hi=hi, n=n).model_copy(
            update={"gold_versions": gold}
        )
        for setup, (lo, v, hi) in values.items()
    ]


def verdicts(new: list[EvalRow], old: list[EvalRow]) -> dict[str, str]:
    return {c.new.setup: c.verdict for c in compare(new, old, METRICS, SETUP_OF).changes}


OLD = {"all": (0.75, 0.80, 0.85), "dtl_low": (0.7, 0.8, 0.9), "diagonal": (0.7, 0.8, 0.9)}


def test_better_when_the_total_improves_and_no_setup_falls_out_of_its_interval():
    new = {"all": (0.8, 0.86, 0.9), "dtl_low": (0.8, 0.92, 0.95), "diagonal": (0.6, 0.7, 0.8)}
    assert verdicts(rows("r_new", new), rows("r_old", OLD)) == {
        "all": "better",
        "dtl_low": "better",
        "diagonal": "worse, within interval",
    }


def test_worse_in_one_setup_beats_a_better_total():
    new = {"all": (0.8, 0.86, 0.9), "dtl_low": (0.8, 0.95, 1.0), "diagonal": (0.6, 0.69, 0.8)}
    assert verdicts(rows("r_new", new), rows("r_old", OLD)) == {
        "all": "worse in diagonal",
        "dtl_low": "better",
        "diagonal": "worse",
    }


@pytest.mark.parametrize(
    ("total", "verdict"), [(0.80, "no change"), (0.76, "worse, within interval"), (0.74, "worse")]
)
def test_a_total_that_does_not_improve_is_not_better(total, verdict):
    new = OLD | {"all": (0.7, total, 0.9)}
    assert verdicts(rows("r_new", new), rows("r_old", OLD))["all"] == verdict


@pytest.mark.parametrize(
    ("value", "verdict"),
    [
        (0.8001, "better, within interval"),
        (0.85, "better, within interval"),
        (0.851, "better"),
    ],
)
def test_a_gain_inside_the_old_interval_says_so(value, verdict):
    new = OLD | {"all": (0.7, value, 0.9)}
    assert verdicts(rows("r_new", new), rows("r_old", OLD))["all"] == verdict


@pytest.mark.parametrize("metric", [("events", "recall_hit"), ("bounces", "position_error_ft")])
def test_rounding_is_no_change_even_when_the_interval_has_no_width(metric):
    old = rows("r_old", {"all": (0.3, 0.3, 0.3)}, metric)
    total = 0.1 + 0.2
    assert total != 0.3
    new = rows("r_new", {"all": (total, total, total)}, metric)
    (change,) = compare(new, old, METRICS, SETUP_OF).changes
    assert (change.verdict, change.change) == ("no change", 0)


@pytest.mark.parametrize(
    ("total", "diagonal", "verdict"),
    [
        (0.86, 0.8, "better"),
        (0.82, 0.8, "better, within interval"),
        (0.80, 0.8, "no change"),
        (0.76, 0.8, "worse, within interval"),
        (0.70, 0.8, "worse"),
        (0.86, 0.6, "worse in diagonal"),
    ],
)
@pytest.mark.parametrize("measured", [True, False])
def test_the_total_names_a_two_game_setup_whatever_its_own_verdict(
    total, diagonal, verdict, measured
):
    old = OLD | {"dtl_high": (0.7, 0.8, 0.9)}
    new = OLD | {"all": (total, total, total), "diagonal": (diagonal, diagonal, diagonal)}
    if measured:
        new["dtl_high"] = (0.4, 0.5, 0.6)
    result = verdicts(rows("r_new", new), rows("r_old", old))
    assert result["all"] == f"{verdict}, with a warning in dtl_high"


def test_a_total_on_two_games_also_names_the_setup_that_got_worse():
    gold = "v_low0 gold-events robby v1; v_high0 gold-events robby v1"
    old = {"all": (0.7, 0.8, 0.9), "dtl_low": (0.7, 0.8, 0.9), "dtl_high": (0.7, 0.8, 0.9)}
    new = {"all": (0.8, 0.95, 1.0), "dtl_low": (0.9, 1.0, 1.0), "dtl_high": (0.4, 0.5, 0.6)}
    assert verdicts(rows("r_new", new, gold=gold), rows("r_old", old, gold=gold)) == {
        "all": "warning: better, on 2 games, with a warning in dtl_high",
        "dtl_low": "warning: better, on 1 game",
        "dtl_high": "warning: worse, on 1 game",
    }


def test_an_error_is_better_when_it_falls():
    error = ("bounces", "position_error_ft")
    old = rows("r_old", {"all": (0.8, 1.0, 1.2), "dtl_low": (0.8, 1.0, 1.2)}, error)
    new = rows("r_new", {"all": (0.5, 0.7, 0.9), "dtl_low": (1.0, 1.3, 1.5)}, error)
    assert verdicts(new, old) == {"all": "worse in dtl_low", "dtl_low": "worse"}
    new = rows("r_new", {"all": (0.5, 0.7, 0.9), "dtl_low": (1.0, 1.1, 1.5)}, error)
    assert verdicts(new, old) == {"all": "better", "dtl_low": "worse, within interval"}


def test_a_setup_with_two_games_is_a_warning_however_many_samples_it_has():
    old = {"all": (0.75, 0.8, 0.85), "dtl_low": (0.7, 0.8, 0.9), "dtl_high": (0.7, 0.8, 0.9)}
    new = {"all": (0.8, 0.86, 0.9), "dtl_low": (0.8, 0.95, 1.0), "dtl_high": (0.4, 0.5, 0.6)}
    assert verdicts(rows("r_new", new), rows("r_old", old)) == {
        "all": "better, with a warning in dtl_high",
        "dtl_low": "better",
        "dtl_high": "warning: worse, on 2 games",
    }


def test_games_are_counted_in_the_smaller_eval_and_only_with_the_metrics_gold():
    few = "v_low0 gold-events robby v1; v_low1 gold-events robby v1; " + "; ".join(
        f"v_low{i} ball robby v1" for i in range(5)
    )
    values = {"all": (0.7, 0.8, 0.9), "dtl_low": (0.7, 0.8, 0.9)}
    new = {"all": (0.8, 0.95, 1.0), "dtl_low": (0.8, 0.95, 1.0)}
    assert verdicts(rows("r_new", new), rows("r_old", values, gold=few)) == {
        "all": "warning: better, on 2 games",
        "dtl_low": "warning: better, on 2 games",
    }


def test_a_metric_without_gold_counts_its_own_samples():
    metric = Metric("calibration", "held_back_error_px", better="lower", gold=())
    key = ("calibration", "held_back_error_px")
    old, new = {"all": (2.0, 2.5, 3.0)}, {"all": (1.0, 1.5, 2.0)}
    for n, verdict in ((2, "warning: better, on 2 samples"), (3, "better")):
        result = compare(
            rows("r_new", new, key, n=n, gold=""),
            rows("r_old", old, key, gold=""),
            [metric],
            SETUP_OF,
        )
        assert [c.verdict for c in result.changes] == [verdict]


def test_information_and_undeclared_metrics_get_no_verdict():
    values = {"all": (0.1, 0.2, 0.3)}
    info, unknown = ("bounces", "close_call_rate"), ("ball", "something_new")
    new = rows("r_new", {"all": (0.8, 0.95, 1.0)}, info) + rows("r_new", values, unknown)
    old = rows("r_old", values, info) + rows("r_old", values, unknown)
    assert [c.verdict for c in compare(new, old, METRICS, SETUP_OF).changes] == [
        "information only",
        "no verdict: the metric declares no direction",
    ]


def test_rows_that_are_not_ok_in_both_runs_are_listed():
    es = EvalSet(run_id="r_new", split="dev", videos=[], evaluated_at=WHEN)
    foot = es.row("players", "foot_error_ft", "all", status="not_measured", reason="waits")
    failed = es.row("bounces", "position_error_ft", "all", status="not_run", reason="no file")
    error = ("bounces", "position_error_ft")
    new = [*rows("r_new", {"all": (0.7, 0.8, 0.9)}), foot, failed]
    old = [
        *rows("r_old", {"all": (1.0, 1.0, 1.0)}, error),
        *rows("r_old", {"all": (0.1, 0.1, 0.1)}, ("ball", "only_old")),
        foot.model_copy(update={"run_id": "r_old"}),
    ]
    result = compare(new, old, METRICS, SETUP_OF)
    assert result.changes == []
    assert [
        (x.metric, x.setup, x.new and x.new.status, x.old and x.old.status)
        for x in result.not_compared
    ] == [
        ("recall_hit", "all", "ok", None),
        ("foot_error_ft", "all", "not_measured", "not_measured"),
        ("position_error_ft", "all", "not_run", "ok"),
        ("only_old", "all", None, "ok"),
    ]


@pytest.mark.parametrize("missing_from", ["new", "old"])
def test_a_setup_in_only_one_run_withholds_better_but_not_worse(missing_from):
    improved = {"all": (0.8, 0.86, 0.9), "dtl_low": (0.8, 0.95, 1.0), "diagonal": (0.8, 0.95, 1.0)}
    new, old = dict(improved), dict(OLD)
    del (new if missing_from == "new" else old)["diagonal"]
    result = verdicts(rows("r_new", new), rows("r_old", old))
    assert result == {"all": "no verdict: diagonal not compared", "dtl_low": "better"}
    new["dtl_low"] = (0.5, 0.6, 0.7)
    assert verdicts(rows("r_new", new), rows("r_old", old))["all"] == "worse in dtl_low"


def test_different_splits_are_refused():
    new, old = rows("r_new", OLD, split="test"), rows("r_old", OLD)
    with pytest.raises(ValueError, match="r_new was scored on test and r_old on dev"):
        compare(new, old, METRICS, SETUP_OF)


IMPROVED = {"all": (0.8, 0.86, 0.9), "dtl_low": (0.8, 0.95, 1.0)}


def test_a_two_game_setup_in_only_one_run_is_a_warning_not_a_block():
    old = {"all": (0.75, 0.8, 0.85), "dtl_low": (0.7, 0.8, 0.9), "dtl_high": (0.7, 0.8, 0.9)}
    assert verdicts(rows("r_new", IMPROVED), rows("r_old", old)) == {
        "all": "better, with a warning in dtl_high",
        "dtl_low": "better",
    }


def test_a_setup_measured_in_neither_run_does_not_block_better():
    old = {"all": (0.75, 0.8, 0.85), "dtl_low": (0.7, 0.8, 0.9)}
    es = EvalSet(run_id="r_new", split="dev", videos=[], evaluated_at=WHEN)
    gap = es.row("events", "recall_hit", "diagonal", status="not_measured", reason="no camera")
    new_rows = [*rows("r_new", IMPROVED), gap]
    old_rows = [*rows("r_old", old), gap.model_copy(update={"run_id": "r_old"})]
    result = compare(new_rows, old_rows, METRICS, SETUP_OF)
    assert [c.verdict for c in result.changes] == ["better", "better"]
    assert [x.setup for x in result.not_compared] == ["diagonal"]


@pytest.mark.parametrize("baseline", [False, True])
def test_a_recording_with_no_finished_gold_game_is_not_counted(baseline):
    log = game_log([rally(hit("p1", 1), hit("p3", 2))])
    worse = edited(log, drop=["e2"])

    def scored(run_id: str, run, unreviewed=()) -> list[EvalRow]:
        third = video(3, log, run, unreviewed=unreviewed)
        es = eval_set(video(1, log, run), video(2, log, run), *([] if baseline else [third]))
        es = replace(es, run_id=run_id, baseline_videos=[third] if baseline else [])
        return score_events(es)

    def verdict(unreviewed=()) -> str:
        new, old = scored("r_new", log, unreviewed), scored("r_old", worse, unreviewed)
        setups = {f"v_5eed00000000e00{n}": "dtl_high" for n in (1, 2, 3)}
        changes = compare(new, old, EVENT_METRICS, setups).changes
        return next(
            c.verdict for c in changes if (c.new.metric, c.new.setup) == ("hit_recall", "all")
        )

    few = "warning: better, on 2 games"
    assert verdict() == (few if baseline else "better")
    assert verdict(unreviewed=["g1_r1"]) == few
