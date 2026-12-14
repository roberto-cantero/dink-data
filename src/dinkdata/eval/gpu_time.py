"""GPU time from each video's run.json, as information (docs/EVAL.md, "GPU time rows").

A video's GPU time is the sum of `wall_s` over the stages that finished (`ok`) on CUDA. The
rows are its mean per video, and the mean per video of each stage. Seconds on a CPU or on MPS
are summed apart, in one row, so a run on a Mac never passes for GPU time. A stage that failed,
or whose files came from another run, adds nothing. A video with no such stage is left out of
the row. A resumed video's total holds only the stages this run ran, so compare stages rather
than totals when some files were copied.
"""

from collections.abc import Callable

from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.contracts.run import STAGE_NAMES, StageRun
from dinkdata.eval.load import EvalSet, RunFiles
from dinkdata.eval.metrics import Metric
from dinkdata.eval.ratios import GameRatio, ratio_rows

STAGE = "gpu_time"
TOTAL = "gpu_seconds_per_video"
PER_STAGE = "gpu_seconds_"
OTHER = "cpu_and_mps_seconds_per_video"
METRICS = [
    Metric(STAGE, name, better="information", gold=())
    for name in (TOTAL, *(f"{PER_STAGE}{name}" for name in STAGE_NAMES), OTHER)
]


def score_gpu_time(eval_set: EvalSet) -> list[EvalRow]:
    """Mean GPU seconds per video, overall and for each stage that used the GPU, then the mean
    CPU and MPS seconds per video."""
    records = [(v, v.run.run) for v in eval_set.videos if v.run.run is not None]
    missing = (
        "no video of the run has a run.json of its own"
        if any(v.run.run_is_for_other for v in eval_set.videos)
        else "the run has no run.json"
    )
    finished = [(v, [s for s in r.stages if s.status == "ok"]) for v, r in records]

    def rows(metric: str, counts: Callable[[StageRun], bool], empty: str) -> list[EvalRow]:
        videos = []
        for video, stages in finished:
            seconds = [s.wall_s for s in stages if counts(s) and s.wall_s is not None]
            if seconds:
                videos.append(GameRatio(video.setup, num=sum(seconds), den=1, empty=empty))
        if not videos:
            reason = empty if records else missing
            return [eval_set.row(STAGE, metric, "all", status="not_measured", reason=reason)]
        return ratio_rows(eval_set, STAGE, metric, videos)

    no_gpu = "no stage of the run finished on CUDA"
    on_gpu = {s.name for _, stages in finished for s in stages if _on_gpu(s)}
    per_stage = [
        row
        for name in STAGE_NAMES
        if name in on_gpu
        for row in rows(f"{PER_STAGE}{name}", lambda s, n=name: _on_gpu(s) and s.name == n, no_gpu)
    ]
    return [
        *rows(TOTAL, _on_gpu, no_gpu),
        *per_stage,
        *rows(OTHER, lambda s: not _on_gpu(s), "no stage of the run finished on a CPU or MPS"),
    ]


def gpu_time_notes(eval_set: EvalSet) -> list[str]:
    """The run's videos with no run.json, unless none of them has one. The loader already
    notes a run.json that names another run or video."""
    if not any(v.run.run is not None or v.run.run_is_for_other for v in eval_set.videos):
        return []
    return [
        f"{v.video_id} has no run.json in the run, so the GPU time rows leave it out."
        for v in eval_set.videos
        if v.run.run is None and not v.run.run_is_for_other and v.run != RunFiles()
    ]


def _on_gpu(stage: StageRun) -> bool:
    return stage.device_type == "cuda"
