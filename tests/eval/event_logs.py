"""Gold and run game logs for the event tests, from the hand-written logs of the stat tests.

`studio_gold` turns a log with bounces in feet into what the studio saves: pixels only.
`edited` makes the run: the same log with known faults.
"""

from collections.abc import Collection, Mapping
from typing import Any

import numpy as np

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.stats import Stats
from dinkdata.court.floor import court_to_image
from dinkdata.eval.load import EvalSet, GoldFile, RunFiles, VideoInputs
from tests.court.cameras import BARREL, SETUPS, looking_at

OTHER = {"p1": "p3", "p2": "p4", "p3": "p1", "p4": "p2", "A": "B", "B": "A"}


def camera(setup: str = "dtl_high", camera_id: str = "c_5eed00000000c101") -> CameraCalibration:
    made = looking_at(**SETUPS[setup], **BARREL)
    return made.model_copy(update={"camera_id": camera_id})


def edited(
    log: EventLog,
    changes: Mapping[str, Mapping[str, Any]] | None = None,
    drop: Collection[str] = (),
    **top: Any,
) -> EventLog:
    """The log with some events changed or dropped, by event id, and `top` fields replaced."""
    data = log.model_dump(mode="json", by_alias=True) | top
    changes = changes or {}
    for game in data["games"]:
        for rally in game["rallies"]:
            rally["events"] = [
                e | changes.get(e["id"], {}) for e in rally["events"] if e["id"] not in drop
            ]
    return EventLog.model_validate(data)


def team_swapped(log: EventLog, rallies: Collection[str] | None = None) -> EventLog:
    """The log with teams A and B the other way round, p1 for p3 and p2 for p4, in every rally or
    in the rally ids given."""
    data = log.model_dump(mode="json", by_alias=True)
    for game in data["games"]:
        for rally in game["rallies"]:
            if rallies is None or rally["id"] in rallies:
                for key in ("server", "receiver"):
                    rally["serve"][key] = OTHER.get(rally["serve"][key])
                rally["winner_team"] = OTHER.get(rally["winner_team"])
                for e in rally["events"]:
                    if e["type"] == "hit":
                        e["player"] = OTHER.get(e["player"])
    return EventLog.model_validate(data)


def late(log: EventLog, event_id: str, frames: int) -> dict[str, Any]:
    """The change that moves an event `frames` later. Its new `t` is made up."""
    event = next(e for e in events_of(log) if e.id == event_id)
    return {"frame": event.frame + frames, "t": event.t + 0.04 * frames}


def events_of(log: EventLog) -> list[Any]:
    return [e for g in log.games for r in g.rallies for e in r.events]


def reviewed(log: EventLog, but: Collection[str] = ()) -> EventLog:
    """The log with every rally reviewed, except the rally ids in `but`. A rally with no end
    reason gets `unexplained`, which the stats read the same way."""
    data = log.model_dump(mode="json", by_alias=True)
    for game in data["games"]:
        for rally in game["rallies"]:
            rally["reviewed"] = rally["id"] not in but
            if rally["reviewed"] and rally["end_reason"] is None:
                rally["end_reason"] = "unexplained"
    return EventLog.model_validate(data)


def studio_gold(log: EventLog, cam: CameraCalibration) -> EventLog:
    size = (cam.image_size.width, cam.image_size.height)
    changes = {}
    for e in events_of(log):
        if e.type == "bounce":
            pixels = None
            if e.court_xy is not None:
                pixels = court_to_image(cam, np.array([e.court_xy]), video_size=size)[0].tolist()
            changes[e.id] = {"image_xy": pixels, "court_xy": None, "in": None}
    return edited(log, changes, camera=None)


def video(
    n: int,
    gold: EventLog | None,
    run: EventLog | None,
    cam: CameraCalibration | None = None,
    *,
    setup: Any = "dtl_high",
    latest: CameraCalibration | None = None,
    stats: Stats | None = None,
    unreviewed: Collection[str] = (),
) -> VideoInputs:
    """One video. Its gold is reviewed, except the rally ids in `unreviewed`."""
    if gold is not None:
        gold = reviewed(gold, but=unreviewed)
    video_id = f"v_5eed00000000e{n:03d}"
    return VideoInputs(
        video_id=video_id,
        camera_id="c_5eed00000000c101",
        setup=setup,
        run=RunFiles(events=run, stats=stats),
        gold_events=None if gold is None else GoldFile("gold-events", video_id, "robby", 1, gold),
        gold_rallies=None,
        gold_ball=None,
        camera=cam,
        fallback_camera=latest,
    )


def eval_set(*videos: VideoInputs) -> EvalSet:
    return EvalSet(run_id="r_synthetic", split="dev", videos=list(videos))
