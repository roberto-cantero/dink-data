"""A made-up bucket for the trained spotter's tests: silver game logs and the ball tracks of a run.

Every game holds one rally that `play` flies. Its silver log starts at the serve and ends just
after the last event, as a labeller marks it. No real footage.
"""

import json
from pathlib import Path

import numpy as np

from dinkdata.contracts.ball import BALL
from dinkdata.contracts.catalog import CATALOG, CatalogRow
from dinkdata.contracts.common import Split, dump
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.tables import column
from tests.events.rallies import SERVE_RETURN_THIRD_NET, Played, Shot, camera, play

RUN_ID = "silver-games"


def video_id(n: int) -> str:
    return f"v_5eed0000{n:08x}"


def made_up_rally(seed: int) -> Played:
    """A serve and 2 to 4 more shots with random targets and times. Every third rally ends in the
    net instead. The ball is lost for 2 to 4 frames on each side of a hit."""
    rng = np.random.default_rng(seed)
    if seed % 3 == 2:
        late = float(rng.uniform(0.0, 0.15))
        shots = [
            Shot(s.player, s.t + late * (i > 0), s.target, s.flight_s)
            for i, s in enumerate(SERVE_RETURN_THIRD_NET)
        ]
        return play(shots, seconds=4.0, hidden_around_hits=int(rng.integers(2, 5)))
    shots = [Shot("p1", 0.0, (rng.uniform(2, 9), rng.uniform(5, 13)), rng.uniform(1.0, 1.2))]
    for n in range(int(rng.integers(2, 5))):
        depth = rng.uniform(3, 12)
        last = shots[-1]
        shots.append(
            Shot(
                "p3" if n % 2 == 0 else "p1",
                last.t + last.flight_s + rng.uniform(0.25, 0.4),
                (rng.uniform(3, 17), 44 - depth if n % 2 == 0 else depth),
                rng.uniform(0.9, 1.2),
            )
        )
    seconds = shots[-1].t + shots[-1].flight_s + 0.3
    return play(shots, seconds=seconds, hidden_around_hits=int(rng.integers(2, 5)))


def silver_log(played: Played, video: str, *, reviewed: bool = True) -> EventLog:
    """`played` as a labeller marks it, from the serve to 5 frames after the last event."""
    times = column(played.frames, "t")
    truth = played.truth
    marks = [(frame, "hit") for frame, _ in truth.hits]
    marks += [(frame, "bounce") for frame, _ in truth.bounces]
    marks += [] if truth.net is None else [(truth.net, "net")]
    kinds = {
        "hit": {"player": None, "shot_index": 1, "volley": False},
        "bounce": {"image_xy": None, "court_xy": None, "in": None, "close_call": False},
        "net": {},
    }
    events = [
        {"id": f"g1_r1_e{n}", "type": kind, "frame": frame, "t": float(times[frame]), "conf": 1.0}
        | kinds[kind]
        for n, (frame, kind) in enumerate(sorted(marks), 1)
    ]
    start, end = events[0]["frame"], events[-1]["frame"] + 5
    log = json.loads(played.log.model_dump_json(by_alias=True))
    log["video"]["id"] = video
    log["games"][0]["rallies"][0] |= {
        "start_frame": start, "start_t": float(times[start]),
        "end_frame": end, "end_t": float(times[end]),
        "winner_team": None, "winner_source": None, "reviewed": reviewed, "events": events,
    }  # fmt: skip
    return EventLog.model_validate(log)


class SilverBucket:
    """`folder` is laid out like the R2 bucket."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.rows: list[CatalogRow] = []
        cam = camera()
        self.camera_id = cam.camera_id
        (folder / "cameras" / cam.camera_id / "v1").mkdir(parents=True)
        dump(cam, folder / "cameras" / cam.camera_id / "v1" / "camera.json")

    def game(self, video: str, played: Played, split: Split = "train") -> None:
        """A game in the catalog, with its ball track in the run."""
        self.rows.append(
            CatalogRow(
                video_id=video, facility_id=f"f_{video[2:]}", camera_id=self.camera_id,
                uploaded_at=None, duration_s=60.0, fps_nominal=30.0, size_bytes=1000,
                setup="dtl_low", split=split, fetched=True, notes=None,
            )
        )  # fmt: skip
        (self.folder / "catalog").mkdir(exist_ok=True)
        CATALOG.write(CATALOG.table(self.rows), self.folder / "catalog" / "catalog.parquet")
        out = self.folder / "runs" / RUN_ID / video
        out.mkdir(parents=True)
        BALL.write(played.ball, out / "ball.parquet")
        (out / "ball_tracker.txt").write_text("v7\n")

    def silver(self, log: EventLog, *, labeller: str = "robby", version: int = 1) -> Path:
        path = self.folder / "labels/silver-events" / log.video_id / labeller / f"v{version}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        dump(log, path)
        return path


def silver_bucket(folder: Path, games: int) -> SilverBucket:
    """`games` train games, each a different made-up rally with its silver labels."""
    bucket = SilverBucket(folder)
    for n in range(games):
        played = made_up_rally(n)
        bucket.game(video_id(n), played)
        bucket.silver(silver_log(played, video_id(n)))
    return bucket
