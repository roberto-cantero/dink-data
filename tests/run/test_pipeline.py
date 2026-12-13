"""The `dink run` orchestrator: stages in order, resuming, forcing and stages not built yet."""

from pathlib import Path

import pytest

from dinkdata.run.pipeline import Stage, StageError, run_stages


class Recorder:
    def __init__(self) -> None:
        self.ran: list[str] = []
        self.lines: list[str] = []

    def stage(self, name: str, *outputs: str, writes: bool = True) -> Stage:
        def run(out: Path) -> None:  # the tests pass the run folder as the context
            self.ran.append(name)
            if writes:
                for o in outputs:
                    (out / o).write_text(name)

        return Stage(name=name, owner="Marti", outputs=outputs, run=run)


def test_stages_run_in_order_and_a_stage_not_built_is_skipped_with_a_note(tmp_path):
    rec = Recorder()
    stages = [
        rec.stage("a", "a.json"),
        Stage("b", "Robby", ("b.json",), None),
        rec.stage("c", "c.json"),
    ]
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    assert rec.ran == ["a", "c"]
    assert any("b: not built yet" in line for line in rec.lines)


def test_a_stage_whose_outputs_exist_is_skipped_so_a_run_resumes(tmp_path):
    rec = Recorder()
    (tmp_path / "a.json").write_text("old")
    run_stages(
        [rec.stage("a", "a.json"), rec.stage("c", "c.json")],
        tmp_path,
        out=tmp_path,
        log=rec.lines.append,
    )
    assert rec.ran == ["c"]
    assert (tmp_path / "a.json").read_text() == "old"


def test_force_reruns_stages_even_when_their_outputs_exist(tmp_path):
    rec = Recorder()
    (tmp_path / "a.json").write_text("old")
    run_stages([rec.stage("a", "a.json")], tmp_path, out=tmp_path, force=True, log=rec.lines.append)
    assert (tmp_path / "a.json").read_text() == "a"


def test_once_a_stage_runs_every_later_stage_runs_again(tmp_path):
    """A new ball.parquet must not leave rallies that ignored it."""
    rec = Recorder()
    (tmp_path / "c.json").write_text("old")
    run_stages([rec.stage("a", "a.json"), rec.stage("c", "c.json")], tmp_path, out=tmp_path,
               log=rec.lines.append)  # fmt: skip
    assert rec.ran == ["a", "c"]


def test_a_named_stage_runs_even_when_its_outputs_exist(tmp_path):
    rec = Recorder()
    (tmp_path / "a.json").write_text("old")
    run_stages([rec.stage("a", "a.json")], tmp_path, out=tmp_path, only=["a"],
               log=rec.lines.append)  # fmt: skip
    assert rec.ran == ["a"]


def test_only_the_named_stages_run(tmp_path):
    rec = Recorder()
    stages = [rec.stage("a", "a.json"), rec.stage("b", "b.json"), rec.stage("c", "c.json")]
    run_stages(stages, tmp_path, out=tmp_path, only=["c", "a"], log=rec.lines.append)
    assert rec.ran == ["a", "c"]


def test_an_unknown_stage_name_is_refused_before_anything_runs(tmp_path):
    rec = Recorder()
    with pytest.raises(StageError, match="no stage named x"):
        run_stages(
            [rec.stage("a", "a.json")], tmp_path, out=tmp_path, only=["x"], log=rec.lines.append
        )
    assert rec.ran == []


def test_a_stage_that_doesnt_write_its_outputs_stops_the_run(tmp_path):
    rec = Recorder()
    stages = [rec.stage("a", "a.json", writes=False), rec.stage("c", "c.json")]
    with pytest.raises(StageError, match="a didn't write a.json"):
        run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    assert rec.ran == ["a"]


def test_a_later_stage_runs_again_once_an_earlier_stage_ran_on_its_own(tmp_path):
    """`--stages rallies` then a plain run must not leave events, stats or reels stale."""
    rec = Recorder()
    stages = [rec.stage("a", "a.json"), rec.stage("c", "c.json")]
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    run_stages(stages, tmp_path, out=tmp_path, only=["a"], log=rec.lines.append)
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    assert rec.ran == ["a", "c", "a", "c"]


def test_a_stage_that_rewrites_an_earlier_stages_file_doesnt_make_itself_stale(tmp_path):
    """The events stage rewrites events.json, which the rallies stage wrote first."""
    rec = Recorder()
    stages = [rec.stage("rallies", "events.json"), rec.stage("events", "c.parquet", "events.json")]
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    assert rec.ran == ["rallies", "events"]


def test_a_stage_whose_work_isnt_all_there_runs_even_when_its_files_exist(tmp_path):
    """Reels left out by an earlier --no-render run."""
    rec = Recorder()
    base = rec.stage("h", "h.json")
    (tmp_path / "h.json").write_text("old")
    unfinished = Stage(base.name, base.owner, base.outputs, base.run, complete=lambda _: False)
    run_stages([unfinished], tmp_path, out=tmp_path, log=rec.lines.append)
    assert rec.ran == ["h"]


def test_a_stage_that_fails_after_writing_runs_again_with_every_later_stage(tmp_path):
    """`--stages players` rewrites players.parquet, then the crops fail."""
    rec = Recorder()
    stages = [rec.stage("a", "a.json"), rec.stage("c", "c.json")]
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)

    def fails(out: Path) -> None:
        (out / "a.json").write_text("half done")
        raise RuntimeError("crops failed")

    with pytest.raises(RuntimeError):
        run_stages([Stage("a", "Marti", ("a.json",), fails), stages[1]], tmp_path,
                   out=tmp_path, only=["a"], log=rec.lines.append)  # fmt: skip
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    assert rec.ran == ["a", "c", "a", "c"]


def test_files_from_before_any_stamp_count_as_done_and_keep_counting(tmp_path):
    """A copied players.parquet is used, not made again, in this run and the next."""
    rec = Recorder()
    (tmp_path / "a.json").write_text("copied")
    stages = [rec.stage("a", "a.json"), rec.stage("c", "c.json")]
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    assert rec.ran == ["c"]


def test_files_left_by_a_failed_stage_dont_count_as_done_once_the_folder_has_had_stamps(tmp_path):
    """The only stamped stage fails after rewriting its file, which empties .stages/."""
    rec = Recorder()
    stages = [rec.stage("a", "a.json"), rec.stage("c", "c.json")]
    run_stages(stages[:1], tmp_path, out=tmp_path, log=rec.lines.append)
    (tmp_path / "c.json").write_text("half done")

    def fails(out: Path) -> None:
        (out / "a.json").write_text("half done")
        raise RuntimeError("crops failed")

    with pytest.raises(RuntimeError):
        run_stages([Stage("a", "Marti", ("a.json",), fails)], tmp_path, out=tmp_path,
                   only=["a"], log=rec.lines.append)  # fmt: skip
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    assert rec.ran == ["a", "a", "c"]


def test_a_copied_file_left_out_by_stages_still_counts_as_done_next_time(tmp_path):
    """A copied players.parquet, then `--stages rallies`, then a plain run: players never runs."""
    rec = Recorder()
    (tmp_path / "a.json").write_text("copied")
    stages = [rec.stage("a", "a.json"), rec.stage("c", "c.json")]
    run_stages(stages, tmp_path, out=tmp_path, only=["c"], log=rec.lines.append)
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    assert rec.ran == ["c"]


def test_before_first_is_called_once_and_only_when_a_stage_runs(tmp_path):
    rec = Recorder()
    calls: list[str] = []
    stages = [rec.stage("a", "a.json"), rec.stage("b", "b.json")]
    for _ in range(2):
        run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append,
                   before_first=lambda: calls.append("called"))  # fmt: skip
    assert calls == ["called"]
