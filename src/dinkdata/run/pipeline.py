"""Running stages in order (DESIGN 5). Shared by both owners.

A stage names the files it writes in the run's video folder. After a stage runs, the pipeline
touches a stamp for it in `.stages/`. A stage is skipped when its files all exist, its stamp is
no older than every earlier stage's, and its `complete` check, if it has one, passes. So a run
that stopped resumes where it stopped, and once an earlier stage runs, in this command or an
earlier one, every later stage runs again: rallies made before ball.parquet existed are made
again once it does. Stamps, not file times, decide this, because the events stage rewrites
events.json, which the rallies stage writes first. Files from before there were stamps, such
as a copied players.parquet, count as done when they were last changed.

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


def _done_at(stage: Stage[C], out: Path) -> int | None:
    """When the stage last finished, in ns, or None when a file it writes is missing."""
    paths = [out / o for o in stage.outputs]
    if not all(p.exists() for p in paths):
        return None
    stamp = out / STAMPS / stage.name
    if stamp.exists():
        return stamp.stat().st_mtime_ns
    return max((p.stat().st_mtime_ns for p in paths), default=0)


def run_stages(
    stages: Sequence[Stage[C]],
    ctx: C,
    *,
    out: Path,
    only: Sequence[str] | None = None,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> None:
    """Run `stages` in their order with `ctx`, writing into `out`. `only` limits the run to the
    stages it names, still in pipeline order."""
    names = [s.name for s in stages]
    for name in only or ():
        if name not in names:
            raise StageError(f"no stage named {name}. The stages are {', '.join(names)}")
    out.mkdir(parents=True, exist_ok=True)
    upstream = 0
    for stage in stages:
        done = _done_at(stage, out)
        if stage.run is None or (only is not None and stage.name not in only):
            if stage.run is None:
                log(f"{stage.name}: not built yet ({stage.owner}), skipped")
            upstream = max(upstream, done or 0)
            continue
        fresh = done is not None and done >= upstream
        if fresh and stage.complete is not None:
            fresh = stage.complete(ctx)
        if fresh and not force and only is None:
            log(f"{stage.name}: {', '.join(stage.outputs)} already there, skipped")
            upstream = max(upstream, done or 0)
            continue
        log(f"{stage.name}: running")
        stage.run(ctx)
        missing = [o for o in stage.outputs if not (out / o).exists()]
        if missing:
            raise StageError(f"{stage.name} didn't write {', '.join(missing)}")
        stamp = out / STAMPS / stage.name
        stamp.parent.mkdir(exist_ok=True)
        stamp.touch()
        upstream = max(upstream, stamp.stat().st_mtime_ns)
