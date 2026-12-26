"""A made-up bucket for the trained spotter's tests: silver game logs and the ball tracks of a run.

Every game holds one rally that `play` flies. Its silver log starts at the serve and ends just
after the last event, as a labeller marks it. No real footage.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyarrow as pa

from dinkdata.contracts.ball import BALL
from dinkdata.contracts.catalog import CATALOG, CatalogRow
from dinkdata.contracts.common import PlayerId, Split, dump, team_of
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.players import players_table, table_rows, write_players
from dinkdata.contracts.tables import column
from tests.events.rallies import (
    SERVE_RETURN_THIRD_NET,
    VIDEO_ID,
    Played,
    Shot,
    camera,
    in_front_of,
    play,
)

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


def four_player_rally(seed: int, server: str = "p1") -> Played:
    """A serve and 3 to 5 more shots, each by either partner. In half of the rallies a player's
    wrist hangs in front of a bounce in the picture (K16)."""
    rng = np.random.default_rng([seed, 4])
    teams = {"near": ("p1", "p2"), "far": ("p3", "p4")}
    near_serves = server in teams["near"]

    def lands(near: bool, low: float, high: float) -> tuple[float, float]:
        depth = float(rng.uniform(low, high))
        return float(rng.uniform(3, 17)), 44 - depth if near else depth

    shots = [Shot(server, 0.0, lands(not near_serves, 5, 13), float(rng.uniform(1.0, 1.2)))]
    for n in range(int(rng.integers(3, 6))):
        near_hits = near_serves == (n % 2 == 1)
        last = shots[-1]
        shots.append(
            Shot(
                str(rng.choice(teams["near" if near_hits else "far"])),
                last.t + last.flight_s + float(rng.uniform(0.25, 0.4)),
                lands(not near_hits, 3, 12),
                float(rng.uniform(0.9, 1.2)),
            )
        )
    stands = {
        "p1": (float(rng.uniform(11, 18)), float(rng.uniform(30, 44))),
        "p2": (float(rng.uniform(2, 9)), float(rng.uniform(30, 44))),
        "p3": (float(rng.uniform(2, 9)), float(rng.uniform(0, 14))),
        "p4": (float(rng.uniform(11, 18)), float(rng.uniform(0, 14))),
    }
    stands[server] = (stands[server][0], 44.5 if near_serves else -0.5)
    if rng.random() < 0.5:
        near_shot = 0 if not near_serves else 1
        partner = "p1" if server == "p2" else "p2"
        stands[partner] = in_front_of(shots[near_shot].target)
    seconds = shots[-1].t + shots[-1].flight_s + 0.3
    return play(shots, seconds=seconds, hidden_around_hits=int(rng.integers(2, 5)), stands=stands)


def four_player_game(seed: int, serves: Sequence[str] = ("p1", "p3", "p2", "p4")) -> "Recorded":
    return record([four_player_rally(100 * seed + n, server) for n, server in enumerate(serves)])


@dataclass(frozen=True)
class Recorded:
    """Several rallies in one recording: the files of its run, and its silver labels."""

    ball: pa.Table
    players: pa.Table
    log: EventLog
    silver: EventLog

    def silver_for(self, video: str) -> EventLog:
        named = self.silver.video.model_copy(update={"id": video})
        return self.silver.model_copy(update={"video": named})


def record(rallies: Sequence[Played]) -> Recorded:
    frame, t = 0, 0.0
    balls, players = [], []
    logs: dict[str, list[dict]] = {"run": [], "silver": []}
    whole = json.loads(rallies[0].log.model_dump_json(by_alias=True))
    for n, played in enumerate(rallies, 1):
        balls.append(_later(played.ball, frame, t))
        players.append(_later(played.players, frame, t))
        for name, log in (("run", played.log), ("silver", silver_log(played, VIDEO_ID))):
            text = log.games[0].rallies[0].model_dump_json(by_alias=True)
            rally = json.loads(text.replace("g1_r1", f"g1_r{n}"))
            for part in (rally, *rally["events"]):
                for key in part.keys() & {"frame", "start_frame", "end_frame"}:
                    part[key] += frame
                for key in part.keys() & {"t", "start_t", "end_t"}:
                    part[key] += t
            logs[name].append(rally)
        frame += len(played.frames)
        t += float(column(played.frames, "t")[-1]) + 1 / 30
    for part in (whole["games"][0], whole["segments"][0]):
        part |= {"end_frame": frame - 1, "end_t": t}
    made = {}
    for name, done in logs.items():
        whole["games"][0]["rallies"] = done
        made[name] = EventLog.model_validate(whole)
    return Recorded(pa.concat_tables(balls), pa.concat_tables(players), made["run"], made["silver"])


def _later(table: pa.Table, frames: int, seconds: float) -> pa.Table:
    for name, by in (("frame", frames), ("t", seconds)):
        at = table.schema.get_field_index(name)
        table = table.set_column(at, table.schema.field(at), pa.array(column(table, name) + by))
    return table


def renamed(played: Recorded, names: Mapping[PlayerId, PlayerId]) -> Recorded:
    """The same recording from a run that names the players differently: `names` goes from the
    real player to the run's id. The silver labels keep the real names."""
    rows = []
    for row in table_rows(played.players):
        assert row.player_id is not None
        run_id = names[row.player_id]
        rows.append(row.model_copy(update={"player_id": run_id, "team": team_of(run_id)}))
    log = played.log.model_copy(deep=True)
    for n, rally in enumerate(log.games[0].rallies):
        serve = {k: names[getattr(rally.serve, k)] for k in ("server", "receiver")}
        log.games[0].rallies[n] = rally.model_copy(
            update={"serve": rally.serve.model_copy(update=serve)}
        )
    return replace(played, players=players_table(rows), log=log)


def silver_log(played: Played, video: str, *, reviewed: bool = True) -> EventLog:
    """`played` as a labeller marks it, from the serve to 5 frames after the last event."""
    times = column(played.frames, "t")
    truth = played.truth
    marks = [(frame, "hit") for frame, _ in truth.hits]
    marks += [(frame, "bounce") for frame, _ in truth.bounces]
    marks += [] if truth.net is None else [(truth.net, "net")]
    hitters = dict(truth.hits)
    kinds = {
        "hit": {"shot_index": 1, "volley": False},
        "bounce": {"image_xy": None, "court_xy": None, "in": None, "close_call": False},
        "net": {},
    }
    events = [
        {"id": f"g1_r1_e{n}", "type": kind, "frame": frame, "t": float(times[frame]), "conf": 1.0}
        | kinds[kind]
        | ({"player": hitters[frame]} if kind == "hit" else {})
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
        self.camera_id = camera().camera_id

    def _calibrate(self, camera_id: str) -> None:
        path = self.folder / "cameras" / camera_id / "v1" / "camera.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        dump(camera().model_copy(update={"camera_id": camera_id}), path)

    def game(
        self,
        video: str,
        played: Played | Recorded,
        split: Split = "train",
        camera_id: str | None = None,
    ) -> None:
        """A game in the catalog, with its ball track, players and rallies in the run. Its camera
        is the synthetic one, under the name `camera_id`."""
        camera_id = camera_id or self.camera_id
        self._calibrate(camera_id)
        self.rows.append(
            CatalogRow(
                video_id=video, facility_id=f"f_{video[2:]}", camera_id=camera_id,
                uploaded_at=None, duration_s=60.0, fps_nominal=30.0, size_bytes=1000,
                setup="dtl_low", split=split, fetched=True, notes=None,
            )
        )  # fmt: skip
        (self.folder / "catalog").mkdir(exist_ok=True)
        CATALOG.write(CATALOG.table(self.rows), self.folder / "catalog" / "catalog.parquet")
        out = self.folder / "runs" / RUN_ID / video
        out.mkdir(parents=True)
        BALL.write(played.ball, out / "ball.parquet")
        write_players(played.players, out / "players.parquet")
        dump(played.log, out / "events.json")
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
