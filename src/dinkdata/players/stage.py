"""The players and rallies stages of `dink run` (DESIGN 5, stages 5, 6 and 9). Owner: Marti.

`run_players` reads the video, finds and tracks everyone on our court, names p1 to p4 and writes
players.parquet and a photo crop per player. `run_rallies` reads players.parquet back, finds the
serves again from the same foot points, and writes the first events.json: game mode segments,
and games and rallies from the serves in game segments, with no events yet. The events stage
fills those in later. It reads them from rallies_stage.json, a copy of that first events.json that
no other stage writes, so the serves' own answers stay in the run. Like events.json the copy stays
internal, because it can rebuild the score. To name the servers of a game together
(`dinkdata.players.server_names`), `run_rallies` reads the frames of each serve's formation from
the video again, because players.parquet keeps no colour.

Both validate what they write against its contract. The models load on first use, never at
import, and pick their device themselves.
"""

from collections import Counter
from collections.abc import Callable
from dataclasses import replace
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
from dinkdata.contracts.players import read_players, write_players
from dinkdata.court.floor import image_to_court
from dinkdata.players.appearance import colour_feature
from dinkdata.players.ball_serves import PeopleByFrame, add_ball_serves
from dinkdata.players.extract import Detect, Pose, ToCourt, extract, players_table, sample_frames
from dinkdata.players.flights import find_flights
from dinkdata.players.game_mode import game_calls, label_runs, mode_segments
from dinkdata.players.naming import name_players
from dinkdata.players.photos import best_photos
from dinkdata.players.play_inputs import HitsSeen, play_inputs
from dinkdata.players.play_model import PlayModel
from dinkdata.players.play_rallies import play_serves
from dinkdata.players.rallies import (
    ServeCall,
    ball_at_rest,
    build_games,
    mark_no_ball,
    serve_calls,
)
from dinkdata.players.serve_time import ball_seen
from dinkdata.players.server_names import FormationColours, name_servers
from dinkdata.players.unknown import KNOWN_CONF
from dinkdata.video.reader import VideoReader

PLAYERS_FILE = "players.parquet"
EVENTS_FILE = "events.json"
RALLIES_FILE = "rallies_stage.json"
"""The game log as the rallies stage wrote it. Only that stage writes this file."""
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
    video: Path | None = None,
    use_ball: bool = True,
    play: PlayModel | None = None,
    hits: HitsSeen | None = None,
    log: Log = print,
) -> EventLog:
    """Write `out`/events.json and its copy `out`/rallies_stage.json from `out`/players.parquet, and
    return the game log. With an `out`/ball.parquet, serve times come from the ball (`serve_time`)
    and serves with no ball after them are dropped (`rallies.mark_no_ball`), under both end rules.
    Serves in games that no formation shows are added from the ball (`ball_serves`). With
    `use_ball` as well, rallies end at the ball (`rallies.rally_end`). Otherwise they end where the
    next serve formation starts. With `video`, the servers of a game are named together from their
    colours (`server_names`). Without it, they keep the names of their tracks.

    With `play`, the rally model, the rallies between a game's first and last serve come from play
    itself (`play_rallies`), and `hits` are what the event spotter saw. `dink run` doesn't use the
    model yet (#340)."""
    table = read_players(out / PLAYERS_FILE)
    ball_path = out / BALL_FILE
    ball = ball_seen(BALL.read(ball_path)) if ball_path.exists() else None
    ball_t = rest_t = None
    if use_ball and ball is not None:
        ball_t, rest_t = ball.t, ball_at_rest(ball, camera.image_size.height)
    times = frames.column("t").to_numpy()
    flights = find_flights(ball, camera) if ball is not None else []
    calls = serve_calls(table, ball, flights)
    if video is None:
        log("rallies: no video, so servers keep the names of their tracks")
    else:
        calls = name_servers(calls, formation_colours(video, frames, table, calls))
    calls = mark_no_ball(calls, ball)
    runs = label_runs(calls)
    from_ball = 0
    if ball is not None and play is not None:
        inputs = play_inputs(ball, camera, table, hits, windows=play.config.windows)
        spans, people = play.play(inputs), PeopleByFrame(table)
        found = {c.frame for c in game_calls(runs)}
        runs = [
            replace(r, calls=play_serves(r.calls, spans, flights, ball, people, hits))
            if r.type == "game"
            else r
            for r in runs
        ]
        from_ball = sum(c.frame not in found for c in game_calls(runs))
    elif ball is not None:
        found = len(game_calls(runs))
        runs = [
            replace(r, calls=add_ball_serves(r.calls, flights, ball, table))
            if r.type == "game"
            else r
            for r in runs
        ]
        from_ball = len(game_calls(runs)) - found
    played = game_calls(runs)
    games = build_games(played, times, ball_t, rest_t, last_t=float(times[-1]), flights=flights)
    segments = mode_segments(runs, games, times)
    dropped = len(played) - sum(len(g.rallies) for g in games)
    ball_note = "with" if ball is not None else "without"
    timed = Counter(c.timed_by for c in calls)
    unknown = sum(c.conf < KNOWN_CONF for c in calls)
    log(
        f"rallies: {len(calls)} serves, {unknown} with an unknown server, and "
        f"{from_ball} more from the ball. {len(played)} in games, {dropped} of them dropped "
        f"with no ball after them, {len(games)} games, {ball_note} a ball track. "
        f"Serve times from the ball "
        f"{timed['ball']}, from the formation {timed['formation']}. Rallies end at the "
        f"{'ball' if ball_t is not None else 'serve'}."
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
    for name in (RALLIES_FILE, EVENTS_FILE):
        dump(game_log, out / name)
    return game_log


def formation_colours(
    video: Path, frames: pa.Table, table: pa.Table, calls: list[ServeCall]
) -> list[FormationColours]:
    """Each serve's four people as mean colour features over all its formation frames, read from
    the video with the boxes and keypoints in players.parquet. Reading only the 10 or 20
    nearest the serve named more servers wrong on the tuning cameras (#264)."""
    frame = table.column("frame").to_numpy()
    boxes = np.asarray(table.column("box").to_pylist(), dtype=np.float64)
    keypoints = np.asarray(table.column("keypoints").to_pylist(), dtype=np.float64)
    out: list[FormationColours] = []
    with VideoReader(video, frames) as reader:
        for call in calls:
            # The receiver's partner is the one person every formation frame shows.
            by_frame = {int(frame[r[3]]): r for r in call.formation_rows}
            features: list[list[np.ndarray]] = [[], [], [], []]
            for seen in reader.iter_frames(min(by_frame), max(by_frame) + 1):
                for k, r in enumerate(by_frame.get(seen.index, ())):
                    if r is not None:
                        features[k].append(colour_feature(seen.image, boxes[r], keypoints[r]))
            out.append(FormationColours(*(np.mean(f, axis=0) if f else None for f in features)))
    return out
