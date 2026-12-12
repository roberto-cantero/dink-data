"""The marker faults of the smoke test's bucket, and the rows they must give.

Marti named the 4 players on frames inside each dev video's first gold game, away from every
serve formation, with pixels from the camera both videos' events.json name. The run's
players.parquet gets rows on the same frames whose boxes stand on the run's foot points, so
each id's marker sits where the renderer would draw it.

V1 (dtl_low): frames 300, 400 and 500, all 4 visible. The run swaps p1 and p2 on frame 500
only, so the game pairs each id with itself and frame 500 fails twice: 10 of 12. Frame 700 has
only 2 entries, so it is left out.
V2 (diagonal): frames 500 and 600. The run calls p3 p4 and p4 p3 on both frames, a swap that
lasts the game, so the pairing undoes it. On frame 600 gold p4 is hidden, so the run id paired
with p4 is left out, and the run's p1 stands 4 ft from p1's click, past the 3 ft reach: 6 of 7.
1 of V2's 8 entries is hidden.
"""

from collections.abc import Mapping
from typing import cast

import numpy as np
import pyarrow as pa

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.common import PlayerId, team_of
from dinkdata.contracts.named_feet import NamedFootLabelRow
from dinkdata.contracts.players import (
    KEYPOINTS,
    PlayerRow,
    players_table,
    read_players,
    write_players,
)
from dinkdata.court.floor import court_to_image
from tests.contracts.examples import example
from tests.eval.bucket import RUN, V1, V2, Bucket

Point = tuple[float, float]
SPOTS: dict[str, Point] = {
    "p1": (5.0, 3.0),
    "p2": (15.0, 3.0),
    "p3": (5.0, 41.0),
    "p4": (15.0, 41.0),
}
SWAP_12 = {"p1": SPOTS["p2"], "p2": SPOTS["p1"], "p3": SPOTS["p3"], "p4": SPOTS["p4"]}
SWAP_34 = {"p1": SPOTS["p1"], "p2": SPOTS["p2"], "p3": SPOTS["p4"], "p4": SPOTS["p3"]}

CLICKS: dict[str, dict[int, Mapping[str, Point | str]]] = {
    V1: {
        300: dict(SPOTS),
        400: dict(SPOTS),
        500: dict(SPOTS),
        700: {"p1": SPOTS["p1"], "p2": "hidden"},
    },
    V2: {500: dict(SPOTS), 600: {**SPOTS, "p4": "hidden"}},
}
RUN_FEET: dict[str, dict[int, Mapping[str, Point]]] = {
    V1: {300: dict(SPOTS), 400: dict(SPOTS), 500: SWAP_12, 700: dict(SPOTS)},
    V2: {500: SWAP_34, 600: {**SWAP_34, "p1": (9.0, 3.0)}},
}


def add_marker_faults(bucket: Bucket) -> None:
    cam = CameraCalibration.model_validate(example("camera"))
    for video_id, frames in CLICKS.items():
        rows = []
        for frame, entries in frames.items():
            for pid, entry in sorted(entries.items()):
                x, y = (None, None) if isinstance(entry, str) else _pixel(cam, entry)
                status = entry if isinstance(entry, str) else "visible"
                rows.append(
                    NamedFootLabelRow.model_validate(
                        {
                            "frame": frame,
                            "t": frame / 100,
                            "player_id": pid,
                            "x": x,
                            "y": y,
                            "status": status,
                            "split": "dev",
                        }
                    )  # fmt: skip
                )
        bucket.named_foot_labels(video_id, "marti", 1, "dev", rows)
        path = bucket.store.root / f"runs/{RUN}/{video_id}/players.parquet"
        table = pa.concat_tables([read_players(path), _tracks(cam, RUN_FEET[video_id])])
        write_players(table.sort_by([("frame", "ascending"), ("track_id", "ascending")]), path)


def _pixel(cam: CameraCalibration, point: Point) -> tuple[float, float]:
    size = (cam.image_size.width, cam.image_size.height)
    x, y = court_to_image(cam, np.array([point]), video_size=size)[0].tolist()
    return x, y


def _tracks(cam: CameraCalibration, frames: Mapping[int, Mapping[str, Point]]) -> pa.Table:
    """Rows whose box's bottom centre, the foot point when keypoints are missing, is the
    pixel of each court point."""
    rows = []
    for frame, points in sorted(frames.items()):
        for track, (pid, point) in enumerate(sorted(points.items()), start=1):
            x, y = _pixel(cam, point)
            rows.append(
                PlayerRow(
                    frame=frame,
                    t=frame / 100,
                    player_id=cast(PlayerId, pid),
                    track_id=track,
                    team=team_of(cast(PlayerId, pid)),
                    box=(x - 5, y - 40, x + 5, y),
                    keypoints=[(0.0, 0.0, 0.0)] * KEYPOINTS,
                    foot_court=point,
                    estimated_foot=False,
                    conf=0.9,
                    foot_conf=0.9,
                )
            )
    return players_table(rows)


MARKER_TABLE = """\
| highlights | marker_on_right_player | 0.842 (0.833 to 0.857), n=19 | \
0.833 (0.833 to 0.833), n=12 | 0.857 (0.857 to 0.857), n=7 |
| highlights | marker_player_not_visible | 0.05 (0 to 0.125), n=20 | 0 (0 to 0), n=12 | \
0.125 (0.125 to 0.125), n=8 |
"""
MARKER_ROWS = [
    ("all", "highlights", "marker_on_right_player", 16 / 19, 10 / 12, 6 / 7, 19, "ok", None),
    ("dtl_low", "highlights", "marker_on_right_player", 10 / 12, 10 / 12, 10 / 12, 12, "ok", None),
    ("diagonal", "highlights", "marker_on_right_player", 6 / 7, 6 / 7, 6 / 7, 7, "ok", None),
    ("all", "highlights", "marker_player_not_visible", 0.05, 0, 0.125, 20, "ok", None),
    ("dtl_low", "highlights", "marker_player_not_visible", 0, 0, 0, 12, "ok", None),
    ("diagonal", "highlights", "marker_player_not_visible", 0.125, 0.125, 0.125, 8, "ok", None),
]
"""The CSV rows, as test_smoke.py lists them."""
