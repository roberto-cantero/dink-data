"""Running stages in order (DESIGN 5). Shared by both owners.

A stage names the files it writes in the run's video folder. After a stage runs, the pipeline
records it in run.json (`dinkdata.contracts.run`) with its status, device, seconds and the time
it finished. A stage is skipped when its files all exist, it finished no earlier than every
stage before it, and its `complete` check, if it has one, passes. So a run that stopped resumes
where it stopped, and once an earlier stage runs, in this command or an earlier one, every later
stage runs again: rallies made before ball.parquet existed are made again once it does. The
recorded times decide this, not file times, because the events stage rewrites events.json, which
the rallies stage writes first. Each new time is later than every time in run.json, even when
the clock isn't, so two stages never tie.

A stage's entry is removed before it runs, and a stage that fails is recorded as failed, so it
runs again next time, with every stage after it. Only in a folder that has never had a run.json
do files that are already there count as done, such as a copied players.parquet. They are
recorded as skipped. Once run.json exists, a file whose stage has no entry may be half written,
so its stage runs. A folder copied from another run keeps that run's order, and its finished
stages become skipped, so their seconds aren't counted again.

`force` runs every stage again, and so does naming it in `only`. A stage that isn't built yet
has no `run` and is skipped with a note, so the stages that are built still run. A stage that
finishes without writing every file it names stops the run.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Generic, TypeVar

from dinkdata.contracts.run import DeviceType, RunRecord, StageRun, StageStatus
from dinkdata.run.device import device_name
from dinkdata.run.record import (
    UNKNOWN_TIME,
    RecordError,
    copied,
    next_time,
    read_record,
    skipped,
    write_record,
)

C = TypeVar("C")


class StageError(RuntimeError):
    """A stage can't run, or didn't do its job."""


@dataclass(frozen=True)
class Stage(Generic[C]):
    name: str
    owner: str
    outputs: tuple[str, ...]
    """Paths the stage writes, relative to the run's video folder."""
    run: Callable[[C], None] | None
    """None until the stage is built."""
    complete: Callable[[C], bool] | None = None
    """Whether work beyond `outputs` is there, such as reels a run asked for."""
    uses_gpu: bool = False
    """Whether it runs on the machine's GPU when there is one. run.json records the others as cpu,
    so a CPU stage on a GPU pod never counts as GPU time."""


@dataclass(frozen=True)
class RunInfo:
    """What run.json says about the run itself."""

    run_id: str
    video_id: str
    device: DeviceType
    """Where a stage with `uses_gpu` runs."""
    code_commit: str
    image_tag: str | None
    device_name: Callable[[DeviceType], str] = device_name


def _now() -> datetime:
    return datetime.now(UTC)


class _Record:
    """The run's run.json, kept on disk as it changes."""

    def __init__(self, out: Path, info: RunInfo, names: Sequence[str]) -> None:
        self.out, self.info, self.names = out, info, names
        self.device: DeviceType = "cpu"
        self.device_name = ""
        fresh = RunRecord(
            schema="dinkdata.run/v1",
            run_id=info.run_id,
            video_id=info.video_id,
            code_commit=info.code_commit,
            image_tag=info.image_tag,
            started_at=_now(),
            stages=[],
        )
        self.command = fresh
        try:
            found = read_record(out)
        except RecordError as error:
            raise StageError(str(error)) from None
        if found is not None and found.video_id != info.video_id:
            raise StageError(f"{out}/run.json is for {found.video_id}, not {info.video_id}")
        self.first_run = found is None
        """Whether the files already here predate any record, so they count as done."""
        if found is None or found.run_id != info.run_id:
            self.data = fresh if found is None else copied(found, fresh)
            write_record(self.data, out)
        else:
            self.data = found

    def done_at(self, stage: Stage[C]) -> datetime | None:
        """When the stage's files were made, or None when it must run."""
        if not all((self.out / o).exists() for o in stage.outputs):
            return None
        entry = next((s for s in self.data.stages if s.name == stage.name), None)
        if entry is None:
            return UNKNOWN_TIME if self.first_run else None
        return None if entry.status == "failed" else entry.finished_at or UNKNOWN_TIME

    def keep(self, stage: Stage[C]) -> None:
        """Record files that were already here as skipped, unless the stage has an entry."""
        if all(s.name != stage.name for s in self.data.stages):
            self._put(skipped(stage.name, None))

    def begin(self, stage: Stage[C]) -> None:
        """Remove the stage's entry, and say that this command ran a stage. The device is named
        here, because a stage that fails can lose it."""
        self.device = self.info.device if stage.uses_gpu else "cpu"
        self.device_name = self.info.device_name(self.device)
        stages = [s for s in self.data.stages if s.name != stage.name]
        self._save(self.command.model_copy(update={"stages": stages}))

    def finish(self, stage: Stage[C], wall_s: float, error: Exception | None) -> datetime:
        """Record a stage that ran or failed, and return its time."""
        status: StageStatus = "ok" if error is None else "failed"
        finished_at = next_time(self.data, _now())
        self._put(
            StageRun(
                name=stage.name,
                status=status,
                finished_at=finished_at,
                device_type=self.device,
                device_name=self.device_name,
                wall_s=round(wall_s, 3),
                error_type=None if error is None else type(error).__name__,
            )
        )
        return finished_at

    def _put(self, entry: StageRun) -> None:
        order = {name: i for i, name in enumerate(self.names)}
        stages = [*self.data.stages, entry]
        stages.sort(key=lambda s: order.get(s.name, len(order)))
        self._save(self.data.model_copy(update={"stages": stages}))

    def _save(self, data: RunRecord) -> None:
        self.data = data
        write_record(data, self.out)


def run_stages(
    stages: Sequence[Stage[C]],
    ctx: C,
    *,
    out: Path,
    info: RunInfo,
    only: Sequence[str] | None = None,
    force: bool = False,
    log: Callable[[str], None] = print,
    before_first: Callable[[list[str]], None] | None = None,
) -> None:
    """Run `stages` in their order with `ctx`, writing into `out`. `only` limits the run to the
    stages it names, still in pipeline order. `before_first` is called once with the names of the
    stages that will run, just before the first of them, and never when every stage is skipped."""
    names = [s.name for s in stages]
    for name in only or ():
        if name not in names:
            raise StageError(f"no stage named {name}. The stages are {', '.join(names)}")
    out.mkdir(parents=True, exist_ok=True)
    record = _Record(out, info, names)
    upstream = UNKNOWN_TIME
    for i, stage in enumerate(stages):
        done = record.done_at(stage)
        if stage.run is None or (only is not None and stage.name not in only):
            if stage.run is None:
                log(f"{stage.name}: not built yet ({stage.owner}), skipped")
            if done is not None:
                record.keep(stage)
                upstream = max(upstream, done)
            continue
        fresh = done is not None and done >= upstream
        if fresh and stage.complete is not None:
            fresh = stage.complete(ctx)
        if fresh and done is not None and not force and only is None:
            log(f"{stage.name}: {', '.join(stage.outputs)} already there, skipped")
            record.keep(stage)
            upstream = max(upstream, done)
            continue
        if before_first is not None:
            # Once one stage runs, so does every later one that `only` allows.
            before_first([s.name for s in stages[i:] if s.run and (only is None or s.name in only)])
            before_first = None
        log(f"{stage.name}: running")
        record.begin(stage)
        start = time.perf_counter()
        try:
            stage.run(ctx)
            missing = [o for o in stage.outputs if not (out / o).exists()]
            if missing:
                raise StageError(f"{stage.name} didn't write {', '.join(missing)}")
        except Exception as error:
            record.finish(stage, time.perf_counter() - start, error)
            raise
        upstream = record.finish(stage, time.perf_counter() - start, None)
