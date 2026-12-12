"""The foot-click faults of the smoke test's bucket, and the rows they must give.

The run's players.parquet (player_faults) shows a serve formation 0.5 s before each serve, on
frame 50 for the serve at 1 s. Marti clicked that frame on both dev videos, with pixels from
the camera both videos' events.json name.

V1 (dtl_low), team A near: one foot exact, one near foot 1 ft short and one far foot 2 ft
long, and the fourth player out of frame. Frame 60 has only 2 entries, so it is left out.
V2 (diagonal), team A far: three feet exact and one player hidden.

So the paired distances are 0, 1 and 2 ft on V1 and 0, 0 and 0 ft on V2. The near half has
0 and 1 on V1 and 0 and 0 on V2, and the far half 2 on V1 and 0 on V2. No visible foot is
missed, 1 of the 8 entries is out of frame, and the run estimated none of its 8 feet on
frame 50 from the hips.
"""

import numpy as np

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.feet import FootLabelRow, FootStatus
from dinkdata.court.floor import court_to_image
from tests.contracts.examples import example
from tests.eval.bucket import V1, V2, Bucket

CLICKS: dict[str, dict[int, list[tuple[float, float] | str]]] = {
    V1: {50: [(5.0, 43.0), (15.0, 42.0), (5.0, 3.0), "out_of_frame"], 60: [(5.0, 43.0), "hidden"]},
    V2: {50: [(5.0, 43.0), (15.0, 29.0), (5.0, 1.0), "hidden"]},
}


def add_foot_faults(bucket: Bucket) -> None:
    cam = CameraCalibration.model_validate(example("camera"))
    size = (cam.image_size.width, cam.image_size.height)
    for video_id, frames in CLICKS.items():
        rows = []
        for frame, entries in frames.items():
            for entry in entries:
                status: FootStatus
                if isinstance(entry, str):
                    x = y = None
                    status = entry  # type: ignore[assignment]
                else:
                    x, y = court_to_image(cam, np.array([entry]), video_size=size)[0].tolist()
                    status = "visible"
                rows.append(
                    FootLabelRow(frame=frame, t=frame / 100, x=x, y=y, status=status, split="dev")
                )
        bucket.foot_labels(video_id, "marti", 1, "dev", rows)


FOOT_TABLE = """\
| players | foot_error_ft | 0 (0 to 1), n=6 | 1 (1 to 1), n=3 | 0 (0 to 0), n=3 |
| players | foot_error_ft_near | 0 (0 to 0.5), n=4 | 0.5 (0.5 to 0.5), n=2 | 0 (0 to 0), n=2 |
| players | foot_error_ft_far | 1 (0 to 2), n=2 | 2 (2 to 2), n=1 | 0 (0 to 0), n=1 |
| players | foot_missed | 0 (0 to 0), n=6 | 0 (0 to 0), n=3 | 0 (0 to 0), n=3 |
| players | foot_out_of_frame | 0.125 (0 to 0.25), n=8 | 0.25 (0.25 to 0.25), n=4 | \
0 (0 to 0), n=4 |
| players | foot_estimated | 0 (0 to 0), n=8 | 0 (0 to 0), n=4 | 0 (0 to 0), n=4 |
"""
FOOT_REASONS = ""
FOOT_ROWS = [
    ("all", "players", "foot_error_ft", 0, 0, 1, 6, "ok", None),
    ("dtl_low", "players", "foot_error_ft", 1, 1, 1, 3, "ok", None),
    ("diagonal", "players", "foot_error_ft", 0, 0, 0, 3, "ok", None),
    ("all", "players", "foot_error_ft_near", 0, 0, 0.5, 4, "ok", None),
    ("dtl_low", "players", "foot_error_ft_near", 0.5, 0.5, 0.5, 2, "ok", None),
    ("diagonal", "players", "foot_error_ft_near", 0, 0, 0, 2, "ok", None),
    ("all", "players", "foot_error_ft_far", 1, 0, 2, 2, "ok", None),
    ("dtl_low", "players", "foot_error_ft_far", 2, 2, 2, 1, "ok", None),
    ("diagonal", "players", "foot_error_ft_far", 0, 0, 0, 1, "ok", None),
    ("all", "players", "foot_missed", 0, 0, 0, 6, "ok", None),
    ("dtl_low", "players", "foot_missed", 0, 0, 0, 3, "ok", None),
    ("diagonal", "players", "foot_missed", 0, 0, 0, 3, "ok", None),
    ("all", "players", "foot_out_of_frame", 0.125, 0, 0.25, 8, "ok", None),
    ("dtl_low", "players", "foot_out_of_frame", 0.25, 0.25, 0.25, 4, "ok", None),
    ("diagonal", "players", "foot_out_of_frame", 0, 0, 0, 4, "ok", None),
    ("all", "players", "foot_estimated", 0, 0, 0, 8, "ok", None),
    ("dtl_low", "players", "foot_estimated", 0, 0, 0, 4, "ok", None),
    ("diagonal", "players", "foot_estimated", 0, 0, 0, 4, "ok", None),
]
"""The CSV rows, as test_smoke.py lists them."""
