"""The report layer of `dink eval`: the markdown table and the CSV history.

`write_csv` appends to `eval/{run_id}.csv` with a conditional write on the ETag. When another
eval wrote first, it reads the file again and retries, up to 5 times, so both keep their rows
(K3 in docs/KNOWN-ISSUES.md, as `dinkdata.data.ingest` does for the catalog).
"""

import tempfile
from collections.abc import Sequence
from pathlib import Path

from dinkdata.contracts.catalog import SETUPS
from dinkdata.contracts.eval_rows import EvalRow, from_csv, to_csv
from dinkdata.data.r2 import Store
from dinkdata.eval.load import gold_labels

ATTEMPTS = 5
STATUS_WORDS = {"not_run": "not run", "not_measured": "not measured"}


def csv_path(run_id: str) -> str:
    return f"eval/{run_id}.csv"


def render_table(
    rows: Sequence[EvalRow], notes: Sequence[str] = (), title: str | None = None
) -> str:
    """A markdown table for the PR: one line per metric, one column per camera setup."""
    if not rows:
        raise ValueError("there are no rows to show")
    present = {r.setup for r in rows}
    setups = ["all", *(s for s in SETUPS if s in present)]
    cells: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        cells.setdefault((row.stage, row.metric), {})[row.setup] = cell(row)
    lines = [
        title or f"### Eval of run {rows[0].run_id} on {rows[0].split}",
        "",
        "| Stage | Metric | " + " | ".join(setups) + " |",
        "|---|---|" + "---|" * len(setups),
    ]
    for (stage, metric), by_setup in cells.items():
        values = [by_setup.get(s, "") for s in setups]
        lines.append(f"| {stage} | {metric} | " + " | ".join(values) + " |")
    reasons = [f"- {r.stage} {r.metric}: {r.reason}" for r in rows if r.status != "ok"]
    if reasons:
        lines += ["", "Not measured or not run:", *reasons]
    gold = gold_labels(rows[0].gold_versions)
    lines += (
        ["", "Gold versions:", *(f"- {g}" for g in gold)] if gold else ["", "Gold versions: none"]
    )
    if notes:
        lines += ["", "Notes:", *(f"- {n}" for n in notes)]
    return "\n".join(lines) + "\n"


def write_csv(
    store: Store, rows: Sequence[EvalRow], attempts: int = ATTEMPTS, path: str | None = None
) -> str:
    """Append `rows` to their run's CSV in `store`, or to `path`, and return the path."""
    run_ids = {r.run_id for r in rows}
    if len(run_ids) != 1:
        raise ValueError(f"write_csv takes the rows of one run, not {sorted(run_ids)}")
    path = path or csv_path(run_ids.pop())
    with tempfile.TemporaryDirectory() as work:
        local = Path(work) / "eval.csv"
        for _ in range(attempts):
            etag = store.get_versioned(path, local)
            old = from_csv(local.read_text()) if etag is not None else []
            local.write_text(to_csv([*old, *rows]))
            if store.put_if(local, path, etag):
                return path
    raise ValueError(f"{path} kept changing during {attempts} tries. Run eval again.")


def cell(row: EvalRow) -> str:
    """A row's value with its interval and sample size, or its status in words."""
    if row.status != "ok":
        return STATUS_WORDS[row.status]
    assert row.value is not None and row.lo is not None and row.hi is not None
    return f"{number(row.value)} ({number(row.lo)} to {number(row.hi)}), n={row.n}"


def number(value: float) -> str:
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.3g}"
