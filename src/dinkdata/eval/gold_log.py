"""Event gold with its bounces in feet, for the bounce rows and the gold stats.

The studio saves a bounce as pixels, with `court_xy` and `in` null. A bounce is on the floor,
so the floor functions can map it (docs/COURT.md).
"""

import numpy as np

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.common import team_of
from dinkdata.contracts.events import Bounce
from dinkdata.contracts.game_log import Camera, EventLog, Rally
from dinkdata.court.floor import image_to_court
from dinkdata.court.zones import Point, half, in_court
from dinkdata.eval.load import VideoInputs
from dinkdata.stats.compute import judge_return, judge_serve, other_team
from dinkdata.stats.shots import first_bounce, hits, last_hit, team_half


def mapped_gold(video: VideoInputs) -> EventLog | None:
    """The video's event gold mapped with its `best_camera`. None without gold or calibration."""
    if video.gold_events is None or video.best_camera is None:
        return None
    return map_bounces(video.gold_events.data, video.best_camera)


def map_bounces(log: EventLog, camera: CameraCalibration) -> EventLog:
    """A copy of `log` with every bounce's `court_xy` and `in` set from its pixels.

    A bounce with no pixels, or with a pixel that isn't on the floor, gets null for both. The
    copy names `camera` as its calibration. Event ids, frames and times don't change. The
    studio's pixels are full-resolution video pixels, the size `camera` was calibrated at.
    """
    points = _court_points(log, camera)
    games = []
    for game in log.games:
        rallies = []
        for rally in game.rallies:
            placed = rally.model_copy(
                update={
                    "events": [
                        e.model_copy(update={"court_xy": points.get(e.id)})
                        if isinstance(e, Bounce)
                        else e
                        for e in rally.events
                    ]
                }
            )
            judged = [
                e.model_copy(update={"in_": landed_in(placed, e)}) if isinstance(e, Bounce) else e
                for e in placed.events
            ]
            rallies.append(placed.model_copy(update={"events": judged}))
        games.append(game.model_copy(update={"rallies": rallies}))
    ref = Camera(id=camera.camera_id, version=camera.version)
    return log.model_copy(update={"camera": ref, "games": games})


def landed_in(rally: Rally, bounce: Bounce) -> bool | None:
    """Whether a bounce of `rally` was in, judged as the stats judge it (docs/STATS.md).

    The stat code judges the serve and the return. A later shot must land in the court on the
    opponents' half, or anywhere in the court when that half or the hitter isn't known, and one
    that ended the rally in the net isn't in. A bounce that isn't a shot's first is judged by
    the court lines. None when the bounce has no position.
    """
    point = bounce.court_xy
    if point is None:
        return None
    shot = next((h for h in hits(rally) if first_bounce(rally, h) is bounce), None)
    if shot is None:
        return in_court(point)
    if shot.shot_index <= 2:
        # A person labelled this rally, so the stats must not hold a close call for review.
        reviewed = rally.model_copy(update={"reviewed": True})
        item = judge_serve(reviewed) if shot.shot_index == 1 else judge_return(reviewed)
        return None if item is None else item.landed_in
    if rally.end_reason == "net" and last_hit(rally) is shot:
        return False
    target = None if shot.player is None else team_half(rally, other_team(team_of(shot.player)))
    return in_court(point) and (target is None or half(point) == target)


def _court_points(log: EventLog, camera: CameraCalibration) -> dict[str, Point]:
    """Each seen bounce's court position by event id. Pixels off the floor are left out."""
    pixels = {
        e.id: e.image_xy
        for g in log.games
        for r in g.rallies
        for e in r.events
        if isinstance(e, Bounce) and e.image_xy is not None
    }
    if not pixels:
        return {}
    size = (camera.image_size.width, camera.image_size.height)
    feet = image_to_court(camera, np.array(list(pixels.values())), video_size=size)
    return {
        event_id: (float(x), float(y))
        for event_id, (x, y) in zip(pixels, feet, strict=True)
        if np.isfinite(x) and np.isfinite(y)
    }
