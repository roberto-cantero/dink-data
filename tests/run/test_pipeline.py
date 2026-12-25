"""The `dink run` orchestrator: stages in order, resuming, forcing and stages not built yet."""

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from dinkdata.contracts.common import load
from dinkdata.contracts.run import RunRecord, StageRun
from dinkdata.run import pipeline
from dinkdata.run.pipeline import RunInfo, Stage, StageError

INFO = RunInfo(
    run_id="r1",
    video_id="v_5eed00000000aa01",
    device="mps",
    code_commit="abc1234",
    image_tag=None,
    device_name=lambda device: f"test {device}",
)


def run_stages(stages, ctx, **kwargs) -> None:
    pipeline.run_stages(stages, ctx, **{"info": INFO, **kwargs})


def record(out: Path) -> RunRecord:
    return load(RunRecord, out / "run.json")


def entries(out: Path) -> dict[str, StageRun]:
    return {s.name: s for s in record(out).stages}


def statuses(out: Path) -> dict[str, str]:
    return {name: s.status for name, s in entries(out).items()}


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


def test_files_from_before_any_record_count_as_done_and_keep_counting(tmp_path):
    """A copied players.parquet is used, not made again, in this run and the next."""
    rec = Recorder()
    (tmp_path / "a.json").write_text("copied")
    stages = [rec.stage("a", "a.json"), rec.stage("c", "c.json")]
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    assert rec.ran == ["c"]


def test_files_left_by_a_failed_stage_dont_count_as_done_once_the_folder_has_a_record(tmp_path):
    """The only recorded stage fails after rewriting its file, which leaves no finished stage."""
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


def test_before_first_is_called_once_with_the_stages_that_will_run(tmp_path):
    rec = Recorder()
    calls: list[list[str]] = []
    unbuilt = Stage("x", "Robby", ("x.json",), None)
    stages = [*(rec.stage(n, f"{n}.json") for n in "abc"), unbuilt]

    def run(**options) -> list[str]:
        rec.ran, calls[:] = [], []
        run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append,
                   before_first=calls.append, **options)  # fmt: skip
        assert calls == ([rec.ran] if rec.ran else [])
        return rec.ran

    assert run() == ["a", "b", "c"]
    assert run() == []
    (tmp_path / "b.json").unlink()
    assert run() == ["b", "c"]
    assert run(only=["c", "a"]) == ["a", "c"]
    assert run(force=True) == ["a", "b", "c"]


def fails(_: object) -> None:
    raise ZeroDivisionError("/Users/someone/private.mp4")


def test_run_json_records_the_run_and_each_stages_device_and_seconds(tmp_path):
    rec = Recorder()
    stages = [
        replace(rec.stage("a", "a.json"), uses_gpu=True),
        Stage("b", "Robby", ("b.json",), None),
        rec.stage("c", "c.json"),
    ]
    info = replace(INFO, image_tag="sha-abc1234")
    before = datetime.now(UTC)
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append, info=info)
    run = record(tmp_path)
    assert (run.run_id, run.video_id) == ("r1", "v_5eed00000000aa01")
    assert (run.code_commit, run.image_tag) == ("abc1234", "sha-abc1234")
    a, c = run.stages
    assert (a.name, a.status, a.device_type, a.device_name) == ("a", "ok", "mps", "test mps")
    assert (c.name, c.status, c.device_type, c.device_name) == ("c", "ok", "cpu", "test cpu")
    assert a.finished_at and c.finished_at
    assert before <= run.started_at <= a.finished_at < c.finished_at <= datetime.now(UTC)
    assert a.wall_s is not None and 0 <= a.wall_s < 5


def test_a_failed_stage_is_recorded_with_its_error_type_and_not_its_message(tmp_path):
    rec = Recorder()
    stages = [rec.stage("a", "a.json"), Stage("b", "Robby", ("b.json",), fails)]
    with pytest.raises(ZeroDivisionError):
        run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    failed = entries(tmp_path)["b"]
    assert (failed.status, failed.error_type) == ("failed", "ZeroDivisionError")
    assert failed.wall_s is not None and failed.device_type == "cpu"
    assert "private" not in (tmp_path / "run.json").read_text()


def test_a_stage_that_doesnt_write_its_outputs_is_recorded_as_failed(tmp_path):
    rec = Recorder()
    with pytest.raises(StageError):
        run_stages([rec.stage("a", "a.json", writes=False)], tmp_path, out=tmp_path,
                   log=rec.lines.append)  # fmt: skip
    assert entries(tmp_path)["a"].error_type == "StageError"


def test_a_stage_skipped_on_resume_keeps_its_entry_and_a_full_resume_changes_nothing(tmp_path):
    rec = Recorder()
    stages = [rec.stage("a", "a.json"), rec.stage("c", "c.json")]
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    before = record(tmp_path)
    newer = replace(INFO, code_commit="def5678")
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append, info=newer)
    assert record(tmp_path) == before
    run_stages(stages, tmp_path, out=tmp_path, only=["c"], log=rec.lines.append, info=newer)
    after = record(tmp_path)
    assert after.stages[0] == before.stages[0]
    assert after.code_commit == "def5678" and after.started_at > before.started_at


def test_a_copied_file_is_recorded_as_skipped_with_no_seconds(tmp_path):
    rec = Recorder()
    (tmp_path / "a.json").write_text("copied")
    run_stages([rec.stage("a", "a.json"), rec.stage("c", "c.json")], tmp_path, out=tmp_path,
               log=rec.lines.append)  # fmt: skip
    assert statuses(tmp_path) == {"a": "skipped", "c": "ok"}
    assert entries(tmp_path)["a"].wall_s is None


def test_a_stage_stopped_midway_has_no_entry_and_runs_again(tmp_path):
    """Ctrl-C, or a pod that stops, after the stage wrote half its file."""
    rec = Recorder()

    def stopped(out: Path) -> None:
        (out / "a.json").write_text("half done")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_stages([Stage("a", "Marti", ("a.json",), stopped)], tmp_path, out=tmp_path,
                   log=rec.lines.append)  # fmt: skip
    assert statuses(tmp_path) == {}
    run_stages([rec.stage("a", "a.json")], tmp_path, out=tmp_path, log=rec.lines.append)
    assert rec.ran == ["a"]


def test_resume_keeps_its_order_when_the_clock_stands_still_or_goes_back(tmp_path, monkeypatch):
    now = datetime(2026, 12, 13, 2, tzinfo=UTC)
    monkeypatch.setattr(pipeline, "_now", lambda: now)
    rec = Recorder()
    stages = [rec.stage("a", "a.json"), rec.stage("c", "c.json")]
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    assert rec.ran == ["a", "c"]
    now -= timedelta(hours=1)
    run_stages(stages, tmp_path, out=tmp_path, only=["a"], log=rec.lines.append)
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    assert rec.ran == ["a", "c", "a", "c"]


def test_a_run_folder_copied_to_a_new_run_id_keeps_its_files_but_not_its_seconds(tmp_path):
    """Trying a change to c: copy the folder, then run `--stages c`."""
    rec = Recorder()
    stages = [rec.stage("a", "a.json"), rec.stage("c", "c.json")]
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    made = entries(tmp_path)["a"].finished_at
    run_stages(stages, tmp_path, out=tmp_path, only=["c"], log=rec.lines.append,
               info=replace(INFO, run_id="r2"))  # fmt: skip
    assert record(tmp_path).run_id == "r2"
    assert statuses(tmp_path) == {"a": "skipped", "c": "ok"}
    assert entries(tmp_path)["a"].finished_at == made
    assert rec.ran == ["a", "c", "c"]


def test_a_copied_run_folder_where_nothing_runs_still_gets_the_new_run_id(tmp_path):
    rec = Recorder()
    stages = [rec.stage("a", "a.json")]
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    run_stages(
        stages, tmp_path, out=tmp_path, log=rec.lines.append, info=replace(INFO, run_id="r2")
    )
    assert rec.ran == ["a"]
    assert record(tmp_path).run_id == "r2"


def test_a_copied_run_folder_keeps_a_stale_stage_stale_and_a_failed_one_unfinished(tmp_path):
    rec = Recorder()
    stages = [rec.stage("a", "a.json"), rec.stage("b", "b.json"), rec.stage("c", "c.json")]
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    run_stages(stages, tmp_path, out=tmp_path, only=["a"], log=rec.lines.append)
    with pytest.raises(ZeroDivisionError):
        run_stages([stages[0], stages[1], Stage("c", "Marti", ("c.json",), fails)], tmp_path,
                   out=tmp_path, only=["c"], log=rec.lines.append)  # fmt: skip
    rec.ran.clear()
    run_stages(
        stages, tmp_path, out=tmp_path, log=rec.lines.append, info=replace(INFO, run_id="r2")
    )
    assert rec.ran == ["b", "c"]


def test_a_folder_from_before_run_json_is_refused(tmp_path):
    """Its .stages/ can't be read any more, so a half-written file would look finished."""
    rec = Recorder()
    (tmp_path / ".stages").mkdir()
    (tmp_path / "a.json").write_text("maybe half done")
    with pytest.raises(StageError, match="new run id"):
        run_stages([rec.stage("a", "a.json")], tmp_path, out=tmp_path, log=rec.lines.append)
    assert rec.ran == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda _: "{", "invalid"),
        (lambda d: json.dumps(d | {"video_id": "v_5eed00000000aa02"}), "v_5eed00000000aa02"),
    ],
    ids=["half written", "another video's"],
)
def test_a_run_json_that_cant_be_trusted_stops_the_run(tmp_path, change, message):
    rec = Recorder()
    stages = [rec.stage("a", "a.json")]
    run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    path = tmp_path / "run.json"
    path.write_text(change(json.loads(path.read_text())))
    with pytest.raises(StageError, match=message):
        run_stages(stages, tmp_path, out=tmp_path, log=rec.lines.append)
    assert rec.ran == ["a"]


def test_a_device_whose_name_is_gone_after_a_failure_doesnt_hide_the_error(tmp_path):
    """Such as a CUDA device lost while the stage ran."""
    lost: list[bool] = []

    def lose(_: object) -> None:
        lost.append(True)
        raise ZeroDivisionError

    def name(device: str) -> str:
        if lost:
            raise RuntimeError("no device")
        return f"test {device}"

    stage = Stage("a", "Marti", ("a.json",), lose, uses_gpu=True)
    with pytest.raises(ZeroDivisionError):
        run_stages([stage], tmp_path, out=tmp_path, log=lambda _: None,
                   info=replace(INFO, device_name=name))  # fmt: skip
    assert entries(tmp_path)["a"].error_type == "ZeroDivisionError"
