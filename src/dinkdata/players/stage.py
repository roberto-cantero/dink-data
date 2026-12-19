"""The players and rallies stages of `dink run` (DESIGN 5, stages 5, 6 and 9). Owner: Marti.

`run_players` reads the video, finds and tracks everyone on our court, names p1 to p4 and writes
players.parquet and a photo crop per player. `run_rallies` reads players.parquet back, finds the
serves again from the same foot points, and writes the first events.json: games, rallies with
their serves and winners, and no events yet. The events stage fills those in later.

Both validate what they write against its contract. The models load on first use, never at
import, and pick their device themselves.
"""

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import get_args

import cv2
import numpy as np
import pyarrow as pa

from dinkdata.contracts.ball import BALL
from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.common import PlayerId, dump, team_of
from dinkdata.contracts.frames import check_log_frames
from dinkdata.contracts.game_log import Camera, EventLog, Player, Video
from dinkdata.contracts.games import Segment
from dinkdata.contracts.players import read_players, write_players
from dinkdata.court.floor import image_to_court
from dinkdata.players.extract import Detect, Pose, ToCourt, extract, players_table, sample_frames
from dinkdata.players.naming import name_players
from dinkdata.players.photos import best_photos
from dinkdata.players.rallies import build_games, serve_calls
from dinkdata.players.serve_time import ball_seen
from dinkdata.video.reader import VideoReader

PLAYERS_FILE = "players.parquet"
EVENTS_FILE = "events.json"
CROPS = "crops"
PLAYER_IDS: tuple[PlayerId, ...] = get_args(PlayerId)
BALL_FILE = "ball.parquet"

Log = Callable[[str], None]


def crop_path(player: PlayerId) -> str:
    """Where a player's photo crop lives, relative to the run's video folder."""
    return f"{CROPS}/{player}.jpg"


def run_players(
    video: Path,
    frames: pa.Table,
    camera: CameraCalibration,
    out: Path,
    *,
    detect: Detect | None = None,
    pose: Pose | None = None,
    to_court: ToCourt | None = None,
    log: Log = print,
) -> pa.Table:
    """Write `out`/players.parquet and `out`/crops/, and return the players table."""
    if detect is None or pose is None:
        from dinkdata.players.models import PersonDetector, RTMPose

        detect, pose = detect or PersonDetector(), pose or RTMPose()
    out.mkdir(parents=True, exist_ok=True)
    with VideoReader(video, frames) as reader:
        first = reader[0].image
        size = (first.shape[1], first.shape[0])

        def floor(pixels: np.ndarray) -> np.ndarray:
            return image_to_court(camera, pixels, video_size=size)

        picked = sample_frames(reader.times, 0.0, float(reader.times[-1]) + 1.0)
        wanted = set(picked)
        sampled = (f for f in reader.iter_frames(picked[0], picked[-1] + 1) if f.index in wanted)
        found = extract(sampled, detect, pose, to_court or floor, log=log)
        log(f"players: {len(found.tracked.frame)} people in {len(picked)} sampled frames")
        ids = name_players(found.tracked)
        table = players_table(found, ids)
        write_players(table, out / PLAYERS_FILE)
        (out / CROPS).mkdir(exist_ok=True)
        for player, seen in best_photos(table, frame_size=size).items():
            x1, y1, x2, y2 = (int(round(v)) for v in seen.box)
            image = reader[seen.frame].image[y1:y2, x1:x2]
            cv2.imwrite(str(out / crop_path(player)), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    named = sorted({p for p in ids if p is not None})
    log(f"players: wrote {PLAYERS_FILE}, named {', '.join(named) or 'nobody'}")
    return table


def run_rallies(
    video_id: str,
    frames: pa.Table,
    camera: CameraCalibration,
    fps_nominal: float,
    out: Path,
    *,
    use_ball: bool = True,
    log: Log = print,
) -> EventLog:
    """Write `out`/events.json from `out`/players.parquet, and return the game log. With an
    `out`/ball.parquet, serve times come from the ball (`serve_time`) under both end rules. With
    `use_ball` as well, rallies end at the ball (`rallies.rally_end`). Otherwise they end where
    the next serve formation starts."""
    table = read_players(out / PLAYERS_FILE)
    ball_path = out / BALL_FILE
    ball = ball_seen(BALL.read(ball_path)) if ball_path.exists() else None
    ball_t = ball.t if use_ball and ball is not None else None
    times = frames.column("t").to_numpy()
    calls = serve_calls(table, ball)
    games = build_games(calls, times, ball_t, last_t=float(times[-1]))
    ball_note = "with" if ball is not None else "without"
    timed = Counter(c.timed_by for c in calls)
    log(
        f"rallies: {len(calls)} serves, {len(games)} games, {ball_note} a ball track. Serve "
        f"times from the ball {timed['ball']}, from the formation {timed['formation']}. "
        f"Rallies end at the {'ball' if ball_t is not None else 'serve'}."
    )
    players = [
        Player(
            id=p,
            team=team_of(p),
            label=f"Player {p[1]}",
            crop=crop_path(p) if (out / crop_path(p)).exists() else None,
        )
        for p in PLAYER_IDS
    ]
    segments = [
        Segment(
            type="game",
            start_frame=g.start_frame,
            end_frame=g.end_frame,
            start_t=g.start_t,
            end_t=g.end_t,
            conf=min(r.serve.conf for r in g.rallies),
        )
        for g in games
    ]
    game_log = EventLog.model_validate(
        {
            "schema": "dinkdata.events/v3",
            "video": Video(
                id=video_id,
                fps_nominal=fps_nominal,
                frames=f"videos/{video_id}.frames.parquet",
                dropped_frames=int(frames.column("dropped_before").to_numpy().sum()),
            ),
            "camera": Camera(id=camera.camera_id, version=camera.version),
            "players": players,
            "segments": segments,
            "games": games,
        }
    )
    errors = check_log_frames(game_log, frames)
    if errors:
        raise ValueError("events.json doesn't match frames.parquet: " + "; ".join(errors))
    dump(game_log, out / EVENTS_FILE)
    return game_log
