"""eval/{run_id}.csv: one row per metric per camera setup."""

import pytest
from pydantic import ValidationError

from dinkdata.contracts.eval_rows import EvalRow, from_csv, to_csv
from tests.contracts.examples import example


def rows() -> list[EvalRow]:
    return [EvalRow.model_validate(r) for r in example("eval_rows")]


def test_example_round_trips_through_csv():
    text = to_csv(rows())
    assert text.splitlines()[0].startswith("schema,run_id,split,setup,stage,metric,value")
    assert from_csv(text) == rows()


def test_a_reason_with_commas_and_quotes_survives():
    row = rows()[-1].model_copy(update={"reason": 'waits for "foot clicks", then labels'})
    assert from_csv(to_csv([row])) == [row]


def test_empty_gold_versions_stay_empty():
    row = rows()[0].model_copy(update={"gold_versions": ""})
    assert from_csv(to_csv([row])) == [row]


def test_a_dirty_commit_is_allowed():
    row = rows()[0].model_copy(update={"eval_commit": "eb268bf-dirty"})
    assert EvalRow.model_validate(row.model_dump(by_alias=True)) == row


def test_an_empty_file_has_no_rows():
    assert from_csv("") == []


def test_from_csv_rejects_an_unknown_column():
    text = to_csv(rows()).replace("eval_commit", "commit", 1)
    with pytest.raises(ValueError, match="columns"):
        from_csv(text)


def test_from_csv_rejects_an_invalid_row():
    text = to_csv(rows()).replace(",ok,", ",fine,", 1)
    with pytest.raises(ValidationError):
        from_csv(text)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda d: d.update(schema="dinkdata.eval_rows/v0"), id="old version"),
        pytest.param(lambda d: d.update(split="train"), id="train split"),
        pytest.param(lambda d: d.update(setup="overhead"), id="unknown setup"),
        pytest.param(lambda d: d.update(stage="Ball Tracker"), id="stage with spaces"),
        pytest.param(lambda d: d.update(value=None), id="ok without a value"),
        pytest.param(lambda d: d.update(lo=3.0), id="lo above value"),
        pytest.param(lambda d: d.update(hi=1.0), id="hi below value"),
        pytest.param(lambda d: d.update(value=float("nan")), id="nan value"),
        pytest.param(lambda d: d.update(n=0), id="ok with no samples"),
        pytest.param(lambda d: d.update(reason="why"), id="ok with a reason"),
        pytest.param(lambda d: d.update(evaluated_at="2026-11-30T10:00:00"), id="naive time"),
        pytest.param(lambda d: d.update(status="not_run"), id="not_run with a value"),
    ],
)
def test_rejects_an_ok_row(change):
    data = example("eval_rows")[0]
    assert data["status"] == "ok"
    change(data)
    with pytest.raises(ValidationError):
        EvalRow.model_validate(data)


def test_a_row_that_is_not_ok_needs_a_reason():
    data = example("eval_rows")[-1]
    assert data["status"] == "not_measured"
    data["reason"] = None
    with pytest.raises(ValidationError):
        EvalRow.model_validate(data)
