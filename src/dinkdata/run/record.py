"""Reading and writing one video's run.json while `dink run` works (DESIGN 5).

The file is replaced in one step after every change, so a run that stops never leaves half a
run.json.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import ValidationError

from dinkdata.contracts.common import dump, load
from dinkdata.contracts.run import RunRecord, StageRun

RUN_FILE = "run.json"
OLD_STAMPS = ".stages"
"""What #151 kept in place of run.json."""

UNKNOWN_TIME = datetime.min.replace(tzinfo=UTC)
"""When a file was made that nothing says the time of. Older than every stage that ran."""


class RecordError(ValueError):
    """A run folder's run.json can't be used."""


def read_record(out: Path) -> RunRecord | None:
    """The folder's run.json, or None when it has none."""
    path = out / RUN_FILE
    if not path.exists():
        if (out / OLD_STAMPS).is_dir():
            raise RecordError(
                f"{out} is from before {RUN_FILE}, so its files may be half written. Use a new "
                "run id, and copy the files you trust into its folder"
            )
        return None
    try:
        return load(RunRecord, path)
    except (ValidationError, ValueError) as error:
        raise RecordError(
            f"{path} is invalid. Use a new run id, and copy the files you trust into its "
            f"folder. {error}"
        ) from None


def write_record(record: RunRecord, out: Path) -> None:
    part = out / f"{RUN_FILE}.part"
    dump(record, part)
    part.replace(out / RUN_FILE)


def skipped(name: str, finished_at: datetime | None) -> StageRun:
    """The entry of a stage whose files this run didn't make."""
    return StageRun(
        name=name,
        status="skipped",
        finished_at=finished_at,
        device_type=None,
        device_name=None,
        wall_s=None,
        error_type=None,
    )


def copied(record: RunRecord, to: RunRecord) -> RunRecord:
    """`to` with the stages another run finished, as skipped. They keep their times, so their
    order holds. A stage that failed there gets no entry, so it runs."""
    stages = [skipped(s.name, s.finished_at) for s in record.stages if s.status != "failed"]
    return to.model_copy(update={"stages": stages})


def next_time(record: RunRecord, now: datetime) -> datetime:
    """`now`, or a microsecond after the latest time in `record` when the clock isn't past it."""
    times = [s.finished_at for s in record.stages if s.finished_at is not None]
    return max(now, max(times) + timedelta(microseconds=1)) if times else now
