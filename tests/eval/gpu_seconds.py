"""run.json files for eval tests, and the GPU time rows they give in the smoke test.

V1 spends 120 s on players on a GPU and 4 s on rallies on the CPU. V2 spends 90 s on players.
So players and the total are (120 + 90) / 2 = 105 s, and the CPU row is 4 s on one video.
"""

from tests.contracts.examples import example
from tests.eval.bucket import RUN, V1, V2, Bucket


def stage(name: str, device: str | None, wall_s: float | None, status: str = "ok") -> dict:
    return {
        "name": name,
        "status": status,
        "finished_at": None,
        "device_type": device,
        "device_name": device and f"a {device}",
        "wall_s": wall_s,
        "error_type": "ValueError" if status == "failed" else None,
    }


def record(video_id: str, *stages: dict, run: str = RUN) -> dict:
    timed = [
        s if s["status"] == "skipped" else s | {"finished_at": f"2026-12-13T02:00:{i:02}Z"}
        for i, s in enumerate(stages)
    ]
    return example("run") | {"run_id": run, "video_id": video_id, "stages": timed}


def add_gpu_seconds(b: Bucket) -> None:
    first = record(V1, stage("players", "cuda", 120.0), stage("rallies", "cpu", 4.0))
    b.write_json(f"runs/{RUN}/{V1}/run.json", first)
    b.write_json(f"runs/{RUN}/{V2}/run.json", record(V2, stage("players", "cuda", 90.0)))


GPU_CELLS = "105 (90 to 120), n=2 | 120 (120 to 120), n=1 | 90 (90 to 90), n=1"
GPU_TABLE = f"""\
| gpu_time | gpu_seconds_per_video | {GPU_CELLS} |
| gpu_time | gpu_seconds_players | {GPU_CELLS} |
| gpu_time | cpu_and_mps_seconds_per_video | 4 (4 to 4), n=1 | 4 (4 to 4), n=1 |  |
"""
GPU_ROWS = [
    ("all", "gpu_time", "gpu_seconds_per_video", 105.0, 90.0, 120.0, 2, "ok", None),
    ("dtl_low", "gpu_time", "gpu_seconds_per_video", 120.0, 120.0, 120.0, 1, "ok", None),
    ("diagonal", "gpu_time", "gpu_seconds_per_video", 90.0, 90.0, 90.0, 1, "ok", None),
    ("all", "gpu_time", "gpu_seconds_players", 105.0, 90.0, 120.0, 2, "ok", None),
    ("dtl_low", "gpu_time", "gpu_seconds_players", 120.0, 120.0, 120.0, 1, "ok", None),
    ("diagonal", "gpu_time", "gpu_seconds_players", 90.0, 90.0, 90.0, 1, "ok", None),
    ("all", "gpu_time", "cpu_and_mps_seconds_per_video", 4.0, 4.0, 4.0, 1, "ok", None),
    ("dtl_low", "gpu_time", "cpu_and_mps_seconds_per_video", 4.0, 4.0, 4.0, 1, "ok", None),
]
