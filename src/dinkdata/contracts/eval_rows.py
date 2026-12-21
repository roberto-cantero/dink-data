"""`eval/{run_id}.csv`: the metric history of one run. Owners: both (docs/EVAL.md, DESIGN 10).

`eval/agreement/{video_id}.csv` holds rows in the same format from `dink eval agreement`. It
scores one labeller's gold against another's on one video. No run is scored, so `run_id` holds
`agreement`.

Long format: each row is one metric for one camera setup, or `all`. A metric added later adds
rows, not columns. `dink eval` appends rows with a conditional write, so two evals at once
both keep theirs. `value`, `lo` and `hi` are set exactly when `status` is `ok`. `lo` and `hi`
are the 95% interval from a bootstrap over whole games. Any other status has a `reason`.
"""

import csv
import io
import math
from typing import Literal

from pydantic import AwareDatetime, Field, model_validator

from dinkdata.contracts.common import CameraSetup, RunId, StrictModel

SCHEMA_NAME = "dinkdata.eval_rows/v1"

Status = Literal["ok", "not_run", "not_measured"]
"""`not_run`: the run has no file for the stage. `not_measured`: the inputs don't exist yet."""


class EvalRow(StrictModel):
    """One metric for one camera setup, or for every video scored. A row of
    `eval/{run_id}.csv` scores a run. A row of `eval/agreement/{video_id}.csv` scores one
    labeller's gold against another's on one video."""

    schema_: Literal["dinkdata.eval_rows/v1"] = Field(alias="schema")
    run_id: RunId = Field(
        description="A pipeline run, as in runs/, or 'agreement' in eval/agreement/{video_id}.csv."
    )
    split: Literal["dev", "test"] = Field(description="Eval never scores train.")
    setup: CameraSetup | Literal["all"]
    stage: str = Field(pattern=r"^[a-z][a-z_]*$", description="Such as calibration or ball.")
    metric: str = Field(pattern=r"^[a-z][a-z0-9_]*$", description="Such as recall_10px.")
    value: float | None = Field(allow_inf_nan=False)
    lo: float | None = Field(allow_inf_nan=False, description="Lower end of the 95% interval.")
    hi: float | None = Field(allow_inf_nan=False, description="Upper end of the 95% interval.")
    n: int = Field(ge=0, description="Sample size, such as games, rallies or calibrations.")
    status: Status
    reason: str | None = Field(max_length=200, description="Why a row isn't ok.")
    gold_versions: str = Field(
        max_length=20000,
        description="The gold files in the eval set, as 'video kind labeller vN; ...'.",
    )
    eval_commit: str = Field(
        pattern=r"^([0-9a-f]{7,40}(-dirty)?|unknown)$",
        description="The eval code's commit, with -dirty when the tree had uncommitted changes.",
    )
    evaluated_at: AwareDatetime

    @model_validator(mode="after")
    def _row_rules(self) -> "EvalRow":
        numbers = (self.value, self.lo, self.hi)
        if self.status == "ok":
            if self.value is None or self.lo is None or self.hi is None:
                raise ValueError("an ok row has a value, lo and hi")
            if not self.lo <= self.value <= self.hi:
                raise ValueError(f"lo {self.lo} <= value {self.value} <= hi {self.hi} must hold")
            if self.n < 1:
                raise ValueError("an ok row has at least one sample")
            if self.reason is not None:
                raise ValueError("an ok row has no reason")
        else:
            if any(x is not None for x in numbers):
                raise ValueError(f"a {self.status} row has no value, lo or hi")
            if not self.reason:
                raise ValueError(f"a {self.status} row needs a reason")
        return self


COLUMNS = [(field.alias or name) for name, field in EvalRow.model_fields.items()]
NULLABLE = {"value", "lo", "hi", "reason"}
"""Columns where an empty cell is null. An empty `gold_versions` stays an empty string."""


def to_csv(rows: list[EvalRow]) -> str:
    """The CSV text for `rows`, with a header. Nulls are empty cells."""
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        data = row.model_dump(mode="json", by_alias=True)
        writer.writerow({k: "" if v is None else _cell(v) for k, v in data.items()})
    return out.getvalue()


def from_csv(text: str) -> list[EvalRow]:
    """Validate and read every row. Raises ValueError for unknown columns and
    pydantic.ValidationError for an invalid row."""
    if not text.strip():
        return []
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames != COLUMNS:
        raise ValueError(f"eval CSV columns must be {', '.join(COLUMNS)}: {reader.fieldnames}")
    return [
        EvalRow.model_validate(
            {k: (None if v == "" and k in NULLABLE else v) for k, v in r.items()}
        )
        for r in reader
    ]


def _cell(value: object) -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("eval values must be finite")
        return repr(value)
    return str(value)
