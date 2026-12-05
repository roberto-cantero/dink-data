"""render_table and write_csv."""

from datetime import UTC, datetime

import pytest

from dinkdata.contracts.eval_rows import from_csv, to_csv
from dinkdata.eval.load import EvalSet
from dinkdata.eval.report import csv_path, render_table, write_csv
from tests.fixtures.folder_store import FolderStore

WHEN = datetime(2026, 12, 5, 10, tzinfo=UTC)


def eval_set(run_id="r_synthetic") -> EvalSet:
    return EvalSet(run_id=run_id, split="dev", videos=[], eval_commit="abc1234", evaluated_at=WHEN)


def rows(run_id="r_synthetic"):
    es = eval_set(run_id)
    return [
        es.row("calibration", "held_back_error_px", "all", value=2.5, lo=2.0, hi=3.0, n=2),
        es.row("calibration", "held_back_error_px", "dtl_low", value=2.0, lo=2.0, hi=2.0, n=1),
        es.row("calibration", "held_back_error_px", "diagonal", value=3.0, lo=3.0, hi=3.0, n=1),
        es.row("players", "foot_error_ft", "all", status="not_measured", reason="waits"),
        es.row("events", "recall_hit", "all", status="not_run", reason="no events.json"),
    ]


def test_the_table_has_a_column_per_setup_and_lists_reasons_and_notes():
    table = render_table(rows(), notes=["Skipped v_x: it is in the test split, not dev."])
    assert table == (
        "### Eval of run r_synthetic on dev\n"
        "\n"
        "| Stage | Metric | all | dtl_low | diagonal |\n"
        "|---|---|---|---|---|\n"
        "| calibration | held_back_error_px | 2.5 (2 to 3), n=2 | 2 (2 to 2), n=1 "
        "| 3 (3 to 3), n=1 |\n"
        "| players | foot_error_ft | not measured |  |  |\n"
        "| events | recall_hit | not run |  |  |\n"
        "\n"
        "Not measured or not run:\n"
        "- players foot_error_ft: waits\n"
        "- events recall_hit: no events.json\n"
        "\n"
        "Gold versions: none\n"
        "\n"
        "Notes:\n"
        "- Skipped v_x: it is in the test split, not dev.\n"
    )


def test_numbers_keep_three_significant_figures():
    es = eval_set()
    row = es.row("ball", "recall_10px", "all", value=0.91234, lo=0.8, hi=0.9567, n=12)
    big = es.row("gpu_time", "gpu_seconds_per_video", "all", value=1234.4, lo=1200, hi=1300, n=3)
    table = render_table([row, big])
    assert "| 0.912 (0.8 to 0.957), n=12 |" in table
    assert "| 1234 (1200 to 1300), n=3 |" in table


def test_the_table_lists_gold_versions():
    es = EvalSet(run_id="r", split="dev", videos=[], eval_commit="abc1234", evaluated_at=WHEN)
    row = es.row("players", "foot_error_ft", "all", status="not_measured", reason="waits")
    row = row.model_copy(update={"gold_versions": "v_a gold-events robby v3; v_b ball marti v1"})
    assert "Gold versions:\n- v_a gold-events robby v3\n- v_b ball marti v1\n" in render_table(
        [row]
    )


def test_write_csv_appends_to_the_runs_file(tmp_path):
    store = FolderStore(tmp_path / "bucket")
    assert write_csv(store, rows()[:2]) == csv_path("r_synthetic") == "eval/r_synthetic.csv"
    write_csv(store, rows()[2:])
    assert from_csv((store.root / "eval/r_synthetic.csv").read_text()) == rows()


def test_two_writers_at_once_both_keep_their_rows(tmp_path):
    store = FolderStore(tmp_path / "bucket")
    first, second = rows()[:2], rows()[2:]
    raced = []

    def other_writer(path: str) -> None:
        if not raced:
            raced.append(path)
            write_csv(store, second)

    store.before_write = other_writer
    write_csv(store, first)
    assert raced == ["eval/r_synthetic.csv"]
    assert from_csv((store.root / "eval/r_synthetic.csv").read_text()) == second + first


def test_write_csv_gives_up_after_five_tries(tmp_path):
    store = FolderStore(tmp_path / "bucket")
    tries = []

    def always_change(path: str) -> None:
        tries.append(path)
        (store.root / path).parent.mkdir(parents=True, exist_ok=True)
        (store.root / path).write_text(to_csv(rows()[: len(tries)]))

    store.before_write = always_change
    with pytest.raises(ValueError, match="5 tries"):
        write_csv(store, rows())
    assert len(tries) == 5


def test_write_csv_takes_rows_of_one_run(tmp_path):
    store = FolderStore(tmp_path / "bucket")
    with pytest.raises(ValueError, match="one run"):
        write_csv(store, rows("r_a") + rows("r_b"))
