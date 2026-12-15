"""Event gold with its bounces in feet, for the bounce rows and the gold stats.

The studio saves a bounce as pixels, with `court_xy` and `in` null. `map_bounces` places them
the way the events stage places a run's bounces, so gold and run share one meaning of `in`.
"""

from dinkdata.contracts.game_log import EventLog
from dinkdata.eval.load import VideoInputs
from dinkdata.events.place import map_bounces

__all__ = ["map_bounces", "mapped_gold"]


def mapped_gold(video: VideoInputs) -> EventLog | None:
    """The video's event gold mapped with its `best_camera`. None without gold or calibration."""
    if video.gold_events is None or video.best_camera is None:
        return None
    return map_bounces(video.gold_events.data, video.best_camera)
