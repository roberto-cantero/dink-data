"""Running stages in order (DESIGN 5). Shared by both owners.

A stage names the files it writes in the run's video folder. After a stage runs, the pipeline
writes a stamp for it in `.stages/`: a counter one higher than any stamp there. A stage is
skipped when its files all exist, its stamp is no lower than every earlier stage's, and its
`complete` check, if it has one, passes. So a run that stopped resumes where it stopped, and
once an earlier stage runs, in this command or an earlier one, every later stage runs again:
rallies made before ball.parquet existed are made again once it does. Counters decide this,
not file times, because the events stage rewrites events.json, which the rallies stage writes
first, and because a coarse file clock can give two stamps the same time.

A stage's stamp is removed before it runs, so a stage that fails has none and runs again next
time, with every stage after it. Only in a folder that `.stages/` has never been made in do
files that are already there count as done, such as a copied players.parquet. They get a stamp
of 0. Once `.stages/` exists, a file with no stamp may be half written, so its stage runs.

`force` runs every stage again, and so does naming it in `only`. A stage that isn't built yet
has no `run` and is skipped with a note, so the stages that are built still run. A stage that
finishes without writing every file it names stops the run.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

C = TypeVar("C")

STAMPS = ".stages"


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


def _stamps(out: Path) -> dict[str, int] | None:
    """The stamps in `.stages/`, or None when the folder has never been made."""
    folder = out / STAMPS
    if not folder.is_dir():
        return None
    return {p.name: int(p.read_text()) for p in folder.iterdir() if p.is_file()}


def _stamp(out: Path, name: str, value: int) -> None:
    (out / STAMPS).mkdir(exist_ok=True)
    (out / STAMPS / name).write_text(str(value))


def _done_at(stage: Stage[C], out: Path, stamps: dict[str, int], legacy: bool) -> int | None:
    """The stage's stamp, 0 for files from before `.stages/` existed, or None when it must
    run."""
    if not all((out / o).exists() for o in stage.outputs):
        return None
    if stage.name in stamps:
        return stamps[stage.name]
    return 0 if legacy else None


def run_stages(
    stages: Sequence[Stage[C]],
    ctx: C,
    *,
    out: Path,
    only: Sequence[str] | None = None,
    force: bool = False,
    log: Callable[[str], None] = print,
    before_first: Callable[[], None] | None = None,
) -> None:
    """Run `stages` in their order with `ctx`, writing into `out`. `only` limits the run to the
    stages it names, still in pipeline order. `before_first` is called once, just before the
    first stage that runs, and never when every stage is skipped."""
    names = [s.name for s in stages]
    for name in only or ():
        if name not in names:
            raise StageError(f"no stage named {name}. The stages are {', '.join(names)}")
    out.mkdir(parents=True, exist_ok=True)
    found = _stamps(out)
    legacy = found is None
    stamps = found or {}
    (out / STAMPS).mkdir(exist_ok=True)
    upstream = 0
    for stage in stages:
        done = _done_at(stage, out, stamps, legacy)
        if stage.run is None or (only is not None and stage.name not in only):
            if stage.run is None:
                log(f"{stage.name}: not built yet ({stage.owner}), skipped")
            if done is not None and stage.name not in stamps:
                stamps[stage.name] = done
                _stamp(out, stage.name, done)
            upstream = max(upstream, done or 0)
            continue
        fresh = done is not None and done >= upstream
        if fresh and stage.complete is not None:
            fresh = stage.complete(ctx)
        if fresh and done is not None and not force and only is None:
            log(f"{stage.name}: {', '.join(stage.outputs)} already there, skipped")
            if stage.name not in stamps:
                stamps[stage.name] = done
                _stamp(out, stage.name, done)
            upstream = max(upstream, done)
            continue
        if before_first is not None:
            before_first()
            before_first = None
        log(f"{stage.name}: running")
        stamps.pop(stage.name, None)
        (out / STAMPS / stage.name).unlink(missing_ok=True)
        stage.run(ctx)
        missing = [o for o in stage.outputs if not (out / o).exists()]
        if missing:
            raise StageError(f"{stage.name} didn't write {', '.join(missing)}")
        upstream = max([upstream, *stamps.values()]) + 1
        stamps[stage.name] = upstream
        _stamp(out, stage.name, upstream)
