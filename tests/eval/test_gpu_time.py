"""GPU seconds per video from run.json, checked against hand-computed rows."""

import pytest

from dinkdata.contracts.run import STAGE_NAMES, RunRecord
from dinkdata.eval.gpu_time import METRICS, gpu_time_notes, score_gpu_time
from dinkdata.eval.load import EvalInputError, EvalSet, RunFiles, VideoInputs, load_eval_set
from dinkdata.eval.score import notes
from tests.eval.bucket import C1, C2, RUN, V1, V2, V3, Bucket
from tests.eval.gpu_seconds import record, stage

TOTAL, OTHER = "gpu_seconds_per_video", "cpu_and_mps_seconds_per_video"


def video(video_id: str, setup: str, *stages: dict, with_record: bool = True) -> VideoInputs:
    run = RunRecord.model_validate(record(video_id, *stages)) if with_record else None
    return VideoInputs(
        video_id=video_id,
        camera_id=C1,
        setup=setup,  # type: ignore[arg-type]
        run=RunFiles(run=run),
        gold_events=None,
        gold_rallies=None,
        gold_ball=None,
        camera=None,
    )


def rows(*videos: VideoInputs) -> dict[tuple[str, str], tuple]:
    scored = score_gpu_time(EvalSet(run_id=RUN, split="dev", videos=list(videos)))
    assert {r.stage for r in scored} == {"gpu_time"}
    return {
        (r.metric, r.setup): (r.value, r.lo, r.hi, r.n) if r.status == "ok" else (r.reason,)
        for r in scored
    }


def test_cuda_seconds_are_summed_per_video_and_averaged_per_stage():
    got = rows(
        video(V1, "dtl_low", stage("players", "cuda", 100.0), stage("ball", "cuda", 20.0)),
        video(V2, "diagonal", stage("players", "cuda", 200.0), stage("rallies", "cpu", 3.0)),
    )
    assert got[TOTAL, "all"] == (160.0, 120.0, 200.0, 2)
    assert got[TOTAL, "dtl_low"] == (120.0, 120.0, 120.0, 1)
    assert got["gpu_seconds_players", "all"] == (150.0, 100.0, 200.0, 2)
    assert got["gpu_seconds_ball", "all"] == (20.0, 20.0, 20.0, 1)
    assert ("gpu_seconds_ball", "diagonal") not in got
    assert got[OTHER, "all"] == (3.0, 3.0, 3.0, 1)
    assert not any(metric == "gpu_seconds_rallies" for metric, _ in got)


def test_a_mac_run_never_counts_as_gpu_time():
    got = rows(video(V1, "dtl_low", stage("players", "mps", 900.0), stage("rallies", "cpu", 2.0)))
    assert got[TOTAL, "all"] == ("no stage of the run finished on CUDA",)
    assert got[OTHER, "all"] == (902.0, 902.0, 902.0, 1)


def test_failed_and_skipped_stages_dont_count():
    got = rows(
        video(
            V1,
            "dtl_low",
            stage("players", None, None, "skipped"),
            stage("ball", "cuda", 50.0, "failed"),
            stage("events", "cuda", 5.0),
        )
    )
    assert got[TOTAL, "all"] == (5.0, 5.0, 5.0, 1)
    assert got[OTHER, "all"] == ("no stage of the run finished on a CPU or MPS",)


def test_a_run_without_run_json_is_not_measured():
    reason = ("the run has no run.json",)
    assert rows(video(V1, "dtl_low", with_record=False)) == {
        (TOTAL, "all"): reason,
        (OTHER, "all"): reason,
    }


def test_every_stage_has_a_declared_metric_for_information():
    declared = {m.name: m.better for m in METRICS}
    assert set(declared) == {TOTAL, OTHER, *(f"gpu_seconds_{name}" for name in STAGE_NAMES)}
    assert set(declared.values()) == {"information"}


@pytest.fixture
def bucket(tmp_path) -> Bucket:
    b = Bucket(tmp_path / "bucket")
    b.video(V1, C1, "dtl_low", "dev")
    b.video(V2, C2, "diagonal", "dev")
    b.video(V3, C2, "diagonal", "dev")
    b.write_json(f"runs/{RUN}/{V1}/run.json", record(V1, stage("players", "cuda", 100.0)))
    b.run_events(V2, None)
    b.gold_rallies(V3, "marti", 1)
    return b


def test_eval_reads_run_json_and_notes_a_run_video_without_one(bucket):
    eval_set = load_eval_set(bucket.store, RUN, "dev", None)
    (total, *_) = score_gpu_time(eval_set)
    assert (total.value, total.n) == (100.0, 1)
    assert gpu_time_notes(eval_set) == [
        f"{V2} has no run.json in the run, so the GPU time rows leave it out."
    ]


OTHER_RUN_NOTE = (
    f"{V1}'s run.json is for run r_other, so the GPU time rows leave it out. Run dink run on the "
    "copied folder to update it."
)
OTHER_VIDEO_NOTE = (
    f"{V1}'s run.json is for {V2} in run {RUN}, so the GPU time rows leave it out. dink run "
    f"refuses this folder, and its other files may be {V2}'s too. Copy the right files into a new "
    "run id."
)
ELSEWHERE = pytest.mark.parametrize(
    ("change", "note"),
    [({"run_id": "r_other"}, OTHER_RUN_NOTE), ({"video_id": V2}, OTHER_VIDEO_NOTE)],
    ids=["another run's", "another video's"],
)


@ELSEWHERE
def test_a_run_json_for_something_else_is_left_out_with_a_note(bucket, change, note):
    copied = record(V1, stage("players", "cuda", 900.0)) | change
    bucket.write_json(f"runs/{RUN}/{V1}/run.json", copied)
    bucket.run_events(V1, None)
    bucket.write_json(f"runs/{RUN}/{V2}/run.json", record(V2, stage("players", "cuda", 70.0)))
    eval_set = load_eval_set(bucket.store, RUN, "dev", None)
    (total, *_) = score_gpu_time(eval_set)
    assert (total.value, total.n) == (70.0, 1)
    assert [n for n in notes(eval_set) if "run.json" in n] == [note]
    (first, *_) = eval_set.videos
    assert first.video_id == V1
    assert first.run.events is not None


@ELSEWHERE
def test_no_run_json_of_its_own_on_any_video_is_not_measured(bucket, change, note):
    bucket.write_json(f"runs/{RUN}/{V1}/run.json", record(V1) | change)
    eval_set = load_eval_set(bucket.store, RUN, "dev", None)
    reason = "no video of the run has a run.json of its own"
    assert {(r.status, r.reason) for r in score_gpu_time(eval_set)} == {("not_measured", reason)}
    assert [n for n in notes(eval_set) if "run.json" in n] == [
        note,
        f"{V2} has no run.json in the run, so the GPU time rows leave it out.",
    ]


def test_an_invalid_run_json_stops_the_eval(bucket):
    bucket.write_json(f"runs/{RUN}/{V1}/run.json", record(V1) | {"run_id": "r_other", "extra": 1})
    with pytest.raises(EvalInputError, match=f"runs/{RUN}/{V1}/run.json"):
        load_eval_set(bucket.store, RUN, "dev", None)
