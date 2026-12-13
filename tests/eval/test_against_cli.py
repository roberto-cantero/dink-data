"""`dink eval --run <new> --against <old>` end to end over CSVs in a synthetic bucket."""

from datetime import UTC, datetime, timedelta

import pytest
from typer.testing import CliRunner

from dinkdata.cli import app
from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.contracts.run import STAGE_NAMES
from dinkdata.eval.load import EvalSet
from dinkdata.eval.report import write_csv
from dinkdata.eval.score import METRICS, score
from tests.eval.bucket import C1, C2, V1, V2, Bucket

runner = CliRunner()
NEW, OLD = "r_new", "r_old"
WHEN = datetime(2026, 12, 5, 10, tzinfo=UTC)
GOLD = f"{V1} gold-events robby v1; {V2} gold-events robby v1"


@pytest.fixture
def bucket(tmp_path) -> Bucket:
    b = Bucket(tmp_path / "bucket")
    b.video(V1, C1, "dtl_low", "dev")
    b.video(V2, C2, "diagonal", "dev")
    return b


def add_eval(
    bucket: Bucket,
    run_id: str,
    error_px: float,
    *,
    hours: int = 0,
    split: str = "dev",
    gold: str = GOLD,
    extra: str | None = None,
) -> list[EvalRow]:
    """Append one eval: a calibration row of `error_px` with 1 px either side, and a pending row."""
    es = EvalSet(
        run_id=run_id,
        split=split,  # type: ignore[arg-type]
        videos=[],
        eval_commit="abc1234",
        evaluated_at=WHEN + timedelta(hours=hours),
    )
    interval = {"value": error_px, "lo": error_px - 1, "hi": error_px + 1}
    rows = [
        es.row("calibration", "held_back_error_px", "all", **interval, n=8),  # type: ignore[arg-type]
        es.row("players", "foot_error_ft", "all", status="not_measured", reason="waits"),
    ]
    if extra is not None:
        rows.append(es.row("ball", extra, "all", value=0.5, lo=0.4, hi=0.6, n=90))
    rows = [r.model_copy(update={"gold_versions": gold}) for r in rows]
    write_csv(bucket.store, rows)
    return rows


def against(bucket: Bucket, *args: str, new: str = NEW, old: str = OLD):
    folder = str(bucket.store.root)
    return runner.invoke(
        app,
        ["eval", "--run", new, "--against", old, "--folder", folder, *args],
        catch_exceptions=False,
    )


def test_the_comparison_uses_the_latest_whole_eval_of_each_run(bucket):
    add_eval(bucket, NEW, 1.0, hours=5)
    add_eval(bucket, NEW, 9.0, hours=2, extra="only_in_an_older_eval")
    add_eval(bucket, OLD, 2.5, hours=1, extra="recall_10px")
    before = {p: p.read_bytes() for p in bucket.store.root.rglob("*.csv")}
    result = against(bucket)
    assert result.exit_code == 0, result.output
    assert result.output == (
        "### Run r_new against r_old on dev\n"
        "\n"
        "- New: r_new, evaluated 2026-12-05 15:00:00 UTC with eval commit abc1234, "
        "the latest of 2 evals on dev\n"
        "- Old: r_old, evaluated 2026-12-05 11:00:00 UTC with eval commit abc1234, "
        "the only eval on dev\n"
        "\n"
        "| Stage | Metric | Setup | Old | New | Change | Verdict |\n"
        "|---|---|---|---|---|---|---|\n"
        "| calibration | held_back_error_px | all | 2.5 (1.5 to 3.5), n=8 "
        "| 1 (0 to 2), n=8 | -1.5 | better |\n"
        "\n"
        "Not compared:\n"
        "- ball recall_10px all: old 0.5 (0.4 to 0.6), n=90, new has no row\n"
        "- Not measured in either eval, for the same reason: players foot_error_ft all\n"
        "\n"
        "Both evals used the same gold versions.\n"
    )
    assert {p: p.read_bytes() for p in bucket.store.root.rglob("*.csv")} == before


def test_different_gold_versions_are_listed(bucket):
    add_eval(bucket, NEW, 1.5, gold=GOLD.replace(f"{V2} gold-events robby v1", f"{V2} x robby v2"))
    add_eval(bucket, OLD, 2.5)
    assert (
        "The evals used different gold versions, so a change can come from the labels. "
        "Score both runs again to compare them on the same gold.\n"
        f"- Only old: {V2} gold-events robby v1\n"
        f"- Only new: {V2} x robby v2\n"
    ) in against(bucket).output


def test_runs_scored_on_different_splits_are_refused(bucket):
    add_eval(bucket, NEW, 1.5, split="test")
    add_eval(bucket, OLD, 2.5)
    result = against(bucket)
    assert result.exit_code == 1
    assert "r_new was scored on test and r_old on dev" in result.output
    result = against(bucket, "--split", "dev")
    assert result.exit_code == 1
    assert "r_new has no eval on dev, only on test" in result.output


def test_split_picks_between_two_shared_splits(bucket):
    for split, error in (("dev", 1.5), ("test", 4.0)):
        add_eval(bucket, NEW, error, split=split)
        add_eval(bucket, OLD, 2.5, split=split)
    result = against(bucket)
    assert result.exit_code == 1
    assert "Pass --split" in result.output
    result = against(bucket, "--split", "test")
    assert result.exit_code == 0, result.output
    assert "| +1.5 | worse |" in result.output


def test_the_shared_split_is_used_when_there_is_one(bucket):
    add_eval(bucket, NEW, 1.5)
    add_eval(bucket, NEW, 1.5, split="test", hours=3)
    add_eval(bucket, OLD, 2.5)
    assert "### Run r_new against r_old on dev\n" in against(bucket).output


def test_a_run_that_was_never_scored_says_how_to_score_it(bucket):
    add_eval(bucket, NEW, 1.5)
    result = against(bucket)
    assert result.exit_code == 1
    assert "eval/r_old.csv: the run has no eval yet. Score it with dink eval" in result.output


def test_an_invalid_csv_stops_with_its_path(bucket):
    add_eval(bucket, NEW, 1.5)
    (bucket.store.root / "eval/r_old.csv").write_text("not,our,columns\n1,2,3\n")
    result = against(bucket)
    assert result.exit_code == 1
    assert "eval/r_old.csv: eval CSV columns must be" in result.output


@pytest.mark.parametrize(
    ("args", "old", "message"),
    [
        (["--split", "train"], OLD, "never train"),
        (["--gold-labeller", "robby"], OLD, "--gold-labeller"),
        ([], NEW, "two different runs"),
    ],
)
def test_options_that_make_no_sense_are_refused(bucket, args, old, message):
    add_eval(bucket, NEW, 1.5)
    add_eval(bucket, OLD, 2.5)
    result = against(bucket, *args, old=old)
    assert result.exit_code == 1
    assert message in result.output


def test_scoring_a_run_still_needs_a_split(bucket):
    result = runner.invoke(app, ["eval", "--run", NEW, "--folder", str(bucket.store.root)])
    assert result.exit_code == 1
    assert "--split" in result.output


def test_every_scored_metric_declares_its_direction():
    """An empty eval set still names every metric, except GPU seconds for each stage, which have
    a row only when the stage ran on a GPU."""
    empty = EvalSet(run_id=NEW, split="dev", videos=[])
    scored = {(r.stage, r.metric) for r in score(empty)}
    declared = [(m.stage, m.name) for m in METRICS]
    assert len(declared) == len(set(declared))
    assert scored <= set(declared)
    assert set(declared) - scored == {("gpu_time", f"gpu_seconds_{name}") for name in STAGE_NAMES}
