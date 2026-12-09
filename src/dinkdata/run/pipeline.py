"""Running stages in order (DESIGN 5). Shared by both owners.

A stage names the files it writes in the run's video folder. A stage whose files all exist is
skipped, so a run that stopped resumes where it stopped. `force` runs it again, and so does
naming it in `only`. Once a stage runs, every later stage runs too, because it may read what
changed: rallies made before ball.parquet existed are made again once it does. A stage that
isn't built yet has no `run` and is skipped with a note, so the stages that are built still run.
A stage that finishes without writing every file it names stops the run.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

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
    rerun = force
    for stage in stages:
        if only is not None and stage.name not in only:
            continue
        if stage.run is None:
            log(f"{stage.name}: not built yet ({stage.owner}), skipped")
            continue
        named = only is not None
        if not (rerun or named) and all((out / o).exists() for o in stage.outputs):
            log(f"{stage.name}: {', '.join(stage.outputs)} already there, skipped")
            continue
        log(f"{stage.name}: running")
        stage.run(ctx)
        rerun = True
        missing = [o for o in stage.outputs if not (out / o).exists()]
        if missing:
            raise StageError(f"{stage.name} didn't write {', '.join(missing)}")
