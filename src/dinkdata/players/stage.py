"""The players and rallies stages of `dink run` (DESIGN 5, stages 5, 6 and 9). Owner: Marti.

`run_players` reads the video, finds and tracks everyone on our court, names p1 to p4 and writes
players.parquet and a photo crop per player. `run_rallies` reads players.parquet back, finds the
serves again from the same foot points, and writes the first events.json: game mode segments,
and games and rallies from the serves in game segments, with no events yet. The events stage
fills those in later. For the colour rule of an unknown server (`dinkdata.players.unknown`),
`run_rallies` reads the frames of each serve's formation from the video again, because
players.parquet keeps no colour.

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
from dinkdata.players.ball_serves import add_ball_serves
from dinkdata.players.extract import Detect, Pose, ToCourt, extract, players_table, sample_frames
from dinkdata.players.flights import find_flights
from dinkdata.players.game_mode import game_calls, label_runs, mode_segments
from dinkdata.players.naming import name_players
from dinkdata.players.photos import best_photos
from dinkdata.players.rallies import (
    ServeCall,
    ball_at_rest,
    build_games,
    mark_colour_unknown,
    mark_no_ball,
    serve_calls,
)
from dinkdata.players.serve_time import ball_seen
from dinkdata.players.unknown import KNOWN_CONF, FormationColours, colour_margins
from dinkdata.video.reader import VideoReader

PLAYERS_FILE = "players.parquet"
EVENTS_FILE = "events.json"
CROPS = "crops"
PLAYER_IDS: tuple[PlayerId, ...] = get_args(PlayerId)
BALL_FILE = "ball.parquet"
COLOUR_FRAMES = 10
"""The formation frames nearest each serve whose colours the colour rule reads. The spike read
the second before the serve, which is about 10 sampled frames."""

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
    log: Log = print,
) -> EventLog:
    """Write `out`/events.json from `out`/players.parquet, and return the game log. With an
    `out`/ball.parquet, serve times come from the ball (`serve_time`) and serves with no ball after
    them are dropped (`rallies.mark_no_ball`), under both end rules. Serves in games that no
    formation shows are added from the ball (`ball_serves`). With
    `use_ball` as well, rallies end at the ball (`rallies.rally_end`). Otherwise they end where
    the next serve formation starts. With `video`, a server whose colours don't tell them from
    their partner is unknown. Without it, that rule is skipped."""
    table = read_players(out / PLAYERS_FILE)
    ball_path = out / BALL_FILE
    ball = ball_seen(BALL.read(ball_path)) if ball_path.exists() else None
    ball_t = rest_t = None
    if use_ball and ball is not None:
        ball_t, rest_t = ball.t, ball_at_rest(ball, camera.image_size.height)
    times = frames.column("t").to_numpy()
    calls = serve_calls(table, ball)
    if video is None:
        log("rallies: no video, so the colour rule for unknown servers is skipped")
    else:
        margins = colour_margins(formation_colours(video, frames, table, calls))
        calls = mark_colour_unknown(calls, margins)
    calls = mark_no_ball(calls, ball)
    runs = label_runs(calls)
    from_ball = 0
    flights = None
    if ball is not None:
        flights = find_flights(ball, camera)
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
    dump(game_log, out / EVENTS_FILE)
    return game_log


def formation_colours(
    video: Path, frames: pa.Table, table: pa.Table, calls: list[ServeCall]
) -> list[FormationColours]:
    """Each serve's four people as mean colour features over the `COLOUR_FRAMES` formation
    frames nearest the serve, read from the video with the boxes and keypoints in
    players.parquet. A serving player those frames never show is None, and the receiving two are
    left out when the frames never show the receiver."""
    frame = table.column("frame").to_numpy()
    boxes = np.asarray(table.column("box").to_pylist(), dtype=np.float64)
    keypoints = np.asarray(table.column("keypoints").to_pylist(), dtype=np.float64)
    out: list[FormationColours] = []
    with VideoReader(video, frames) as reader:
        for call in calls:
            # The receiver's partner is the one person every formation frame shows.
            nearest = sorted(call.formation_rows, key=lambda r: abs(int(frame[r[3]]) - call.frame))
            by_frame = {int(frame[r[3]]): r for r in nearest[:COLOUR_FRAMES]}
            features: list[list[np.ndarray]] = [[], [], [], []]
            for seen in reader.iter_frames(min(by_frame), max(by_frame) + 1):
                rows = by_frame.get(seen.index)
                if rows is None:
                    continue
                for k, r in enumerate(rows):
                    if r is None:
                        continue
                    features[k].append(colour_feature(seen.image, boxes[r], keypoints[r]))
            server, partner, *receiving = (np.mean(f, axis=0) if f else None for f in features)
            both_receiving = [f for f in receiving if f is not None]
            out.append(
                FormationColours(
                    server=call.server,
                    receiver=call.receiver,
                    serving=(server, partner),
                    receiving=np.stack(both_receiving)
                    if call.receiver is not None and len(both_receiving) == 2
                    else None,
                )
            )
    return out
