"""Gold and run rallies for the rally and serve-state tests, with times written out.

A rally is `(start_t, end_t, server, side)`. Frames are made up from the rally's position and
never agree with the times, so only `t` can match.
"""

from typing import Any

import pyarrow as pa

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.highlights import Highlights
from dinkdata.contracts.rallies import RallyLabels
from dinkdata.eval.load import EvalSet, GoldFile, RunFiles, VideoInputs

Spec = tuple[float, float, str, str]
"""A rally's start_t, end_t, server and side."""


def at(start_t: float, end_t: float, server: str = "p1", side: str = "right") -> Spec:
    return (start_t, end_t, server, side)


def event_log(
    video_id: str, *games: list[Spec], reviewed: bool = True, hits: bool = True
) -> EventLog:
    """A game log of `games`, each a list of rallies. A game spans 1 s either side of its
    rallies. Each rally has one hit by its server, when `hits`."""
    out: list[dict[str, Any]] = []
    n = 0
    for g, specs in enumerate(games, start=1):
        rallies = []
        first = n
        for r, (start_t, end_t, server, side) in enumerate(specs, start=1):
            frame = 1000 * n + 10
            events = []
            if hits:
                events.append(
                    {"id": f"e{n}", "type": "hit", "frame": frame + 1, "t": start_t + 0.01}
                    | {"conf": 1.0, "player": server, "shot_index": 1, "volley": False}
                )
            rallies.append(
                {
                    "id": f"g{g}_r{r}",
                    "start_t": start_t,
                    "end_t": end_t,
                    "start_frame": frame,
                    "end_frame": frame + 500,
                    "serve": _serve(server, side),
                    "winner_team": None,
                    "winner_source": None,
                    "replay": False,
                    "end_reason": "unexplained",
                    "reviewed": reviewed,
                    "conf": 1.0,
                    "events": events,
                }
            )
            n += 1
        out.append(
            {
                "id": f"g{g}",
                "start_t": specs[0][0] - 1.0,
                "end_t": specs[-1][1] + 1.0,
                "start_frame": 1000 * first,
                "end_frame": 1000 * n,
                "rallies": rallies,
            }
        )
    return EventLog.model_validate(
        {
            "schema": "dinkdata.events/v3",
            "video": {
                "id": video_id,
                "fps_nominal": 30,
                "frames": f"videos/{video_id}.frames.parquet",
                "dropped_frames": 0,
            },
            "camera": None,
            "players": [
                {"id": p, "team": t, "label": f"Player {p[1]}", "crop": None}
                for p, t in [("p1", "A"), ("p2", "A"), ("p3", "B"), ("p4", "B")]
            ],
            "segments": [],
            "games": out,
        }
    )


def ended(log: EventLog, *reasons: str | None) -> EventLog:
    """`log` with each rally's end reason, in time order."""
    data = log.model_dump(mode="json", by_alias=True)
    rallies = [r for g in data["games"] for r in g["rallies"]]
    for rally, reason in zip(rallies, reasons, strict=True):
        rally["end_reason"] = reason
    return EventLog.model_validate(data)


def rally_labels(video_id: str, *games: list[Spec], labeller: str = "marti") -> RallyLabels:
    """Rally gold of `games`, each spanning 1 s either side of its rallies. Every winner is
    unknown and every game was cut off, so any server fits the score."""
    out = []
    for g, specs in enumerate(games, start=1):
        rallies = [
            {
                "id": f"g{g}_r{r}",
                "start_t": start_t,
                "end_t": end_t,
                "serve": _serve(server, side) | {"conf": 1.0},
                "score_before": "0-0-2" if server in ("p1", "p2") else "0-0-1",
                "winner_team": None,
                "replay": False,
                "rule_deviations": [],
            }
            for r, (start_t, end_t, server, side) in enumerate(specs, start=1)
        ]
        rallies[0]["score_before"] = "0-0-2"
        out.append(
            {
                "id": f"g{g}",
                "start_t": specs[0][0] - 1.0,
                "end_t": specs[-1][1] + 1.0,
                "target": 11,
                "finished": False,
                "winner_team": None,
                "final_score": {"A": 0, "B": 0},
                "rallies": rallies,
            }
        )
    return RallyLabels.model_validate(
        {"schema": "dinkdata.rallies/v2", "video_id": video_id, "labeller": labeller, "games": out}
    )


def video(
    n: int,
    *,
    run: EventLog | None = None,
    events: EventLog | None = None,
    rallies: RallyLabels | None = None,
    setup: Any = "dtl_low",
    players: pa.Table | None = None,
    highlights: Highlights | None = None,
    camera: CameraCalibration | None = None,
    duration_s: float | None = None,
) -> VideoInputs:
    """Video `n` with the given run files, event gold and rally gold, and the recording's length
    when given. The files' video ids don't have to agree, because the scorers never read them."""
    video_id = f"v_5eed00000000e{n:03d}"
    return VideoInputs(
        video_id=video_id,
        camera_id="c_5eed00000000c101",
        setup=setup,
        run=RunFiles(events=run, players=players, highlights=highlights),
        gold_events=None
        if events is None
        else GoldFile("gold-events", video_id, "robby", 1, events),
        gold_rallies=None
        if rallies is None
        else GoldFile("gold-rallies", video_id, "marti", 1, rallies),
        gold_ball=None,
        camera=camera,
        duration_s=duration_s,
    )


def eval_set(*videos: VideoInputs) -> EvalSet:
    return EvalSet(run_id="r_synthetic", split="dev", videos=list(videos))


def _serve(server: str, side: str) -> dict[str, Any]:
    receiver = "p3" if server in ("p1", "p2") else "p1"
    return {"server": server, "side": side, "receiver": receiver, "conf": 0.9}
