"""run.json: what each stage of one run did, on what device and for how long."""

import json

import pytest
from pydantic import ValidationError

from dinkdata.contracts.common import dump, load
from dinkdata.contracts.run import RunRecord
from tests.contracts.examples import example


def stage(data: dict, name: str) -> dict:
    return next(s for s in data["stages"] if s["name"] == name)


def test_example_round_trips(tmp_path):
    record = RunRecord.model_validate(example("run"))
    dump(record, tmp_path / "run.json")
    assert json.loads((tmp_path / "run.json").read_text()) == example("run")
    assert load(RunRecord, tmp_path / "run.json") == record


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda d: d.update(image_tag=None), id="no image outside Docker"),
        pytest.param(lambda d: d.update(code_commit="unknown"), id="no git checkout"),
        pytest.param(lambda d: d.update(code_commit="abc1234-dirty"), id="uncommitted changes"),
        pytest.param(lambda d: d.update(stages=[]), id="nothing has finished"),
        pytest.param(
            lambda d: stage(d, "ball").update(finished_at="2026-12-12T00:00:00Z"),
            id="skipped, made by another run",
        ),
    ],
)
def test_accepts(change):
    data = example("run")
    change(data)
    RunRecord.model_validate(data)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param(lambda d: stage(d, "players").update(status="done"), "status", id="status"),
        pytest.param(
            lambda d: stage(d, "players").update(device_type="tpu"), "device_type", id="device"
        ),
        pytest.param(lambda d: stage(d, "players").update(wall_s=-1), "wall_s", id="negative"),
        pytest.param(
            lambda d: stage(d, "players").update(wall_s=None), "players: an ok stage", id="no time"
        ),
        pytest.param(
            lambda d: stage(d, "rallies").update(device_name=None),
            "rallies: a failed stage",
            id="no device",
        ),
        pytest.param(
            lambda d: stage(d, "ball").update(wall_s=1.0),
            "ball: a skipped stage",
            id="skipped time",
        ),
        pytest.param(
            lambda d: stage(d, "rallies").update(error_type=None), "error_type", id="no error"
        ),
        pytest.param(
            lambda d: stage(d, "players").update(error_type="ValueError"), "error_type", id="error"
        ),
        pytest.param(
            lambda d: stage(d, "rallies").update(error_type="no file /Users/x"),
            "error_type",
            id="a message, not a class name",
        ),
        pytest.param(
            lambda d: d["stages"].append(stage(d, "ball")), "ball appears twice", id="twice"
        ),
        pytest.param(
            lambda d: stage(d, "rallies").update(finished_at=stage(d, "players")["finished_at"]),
            "same finished_at",
            id="a tie resume can't order",
        ),
        pytest.param(lambda d: d.update(started_at="2026-12-13T02:00:00"), "timezone", id="naive"),
    ],
)  # fmt: skip
def test_rejects(change, message):
    data = example("run")
    change(data)
    with pytest.raises(ValidationError, match=message):
        RunRecord.model_validate(data)
