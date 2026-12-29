"""Synthetic rallies for the events tests: a ball flying under gravity, seen by a synthetic camera.

`play` flies the ball in court feet from shot to shot, bounces it off the floor and stops it in
the net, then projects every frame through the camera. No real footage. Each shot names its
hitter, when it is hit and where it should land. The ball is hidden for a few frames around
each hit, because the tracker loses a ball that touches a player (K14).

Court reminder (docs/COURT.md): y = 0 is the far baseline, 22 the net, 44 the near baseline.
Team A (p1, p2) plays at the near end and team B (p3, p4) at the far end.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from dinkdata.contracts.ball import BALL, BallRow
from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.common import dump
from dinkdata.contracts.frames import FRAMES, FrameRow
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.players import KEYPOINTS, PlayerRow, players_table, write_players
from dinkdata.court.floor import court_to_image, rotation
from tests.court.cameras import SETUPS, looking_at

VIDEO_ID = "v_5eed000000015601"
FPS = 30.0
G = 32.17
"""Gravity in ft/s^2."""
RESTITUTION = 0.6
"""A bounce keeps this share of the ball's speed up."""
FRICTION = 0.85
"""A bounce keeps this share of the ball's speed along the floor."""
NET_TOP_FT = 3.0
HIT_HEIGHT_FT = 2.5
WRIST_FT = 3.0
"""How high a wrist hangs at a player's side."""
LEAD_S = 1.0
"""Frames before the serve, so the rally starts inside the video."""

Stands = dict[str, tuple[float, float]]
STANDS: Stands = {
    "p1": (14.0, 44.5),
    "p2": (6.0, 44.5),
    "p3": (5.0, -0.5),
    "p4": (15.0, 14.0),
}
"""Where each player stands: the serving team at its baseline, the receiver at the far baseline
and the receiver's partner at the kitchen line."""


def camera() -> CameraCalibration:
    """A camera 15 ft up behind the near baseline, looking down the court."""
    return looking_at(**SETUPS["dtl_high"])


def in_front_of(point: tuple[float, float]) -> tuple[float, float]:
    """Where a player stands when a ball on the floor at `point` is behind their hanging wrist in
    the picture. At the near end the ball then bounces just in front of them (K16)."""
    cam = camera()
    eye = -rotation(cam.rotation).T @ np.asarray(cam.translation)
    share = WRIST_FT / -eye[2]
    x, y = (p + (e - p) * share for p, e in zip(point, eye[:2], strict=True))
    return float(x) - 1.0, float(y)


@dataclass(frozen=True)
class Shot:
    player: str
    t: float
    """When the shot is hit, in seconds after the serve."""
    target: tuple[float, float]
    """Where the shot would land, in court feet."""
    flight_s: float
    """Seconds from the hit to that landing."""


@dataclass
class Truth:
    """What really happened, in frame indices."""

    hits: list[tuple[int, str]] = field(default_factory=list)
    bounces: list[tuple[int, tuple[float, float]]] = field(default_factory=list)
    net: int | None = None


@dataclass
class Played:
    frames: pa.Table
    ball: pa.Table
    players: pa.Table
    log: EventLog
    truth: Truth
    cam: CameraCalibration


def frame_times(seconds: float, dropped: tuple[int, ...] = (17,)) -> np.ndarray:
    """Timestamps at 30 fps, with the frames in `dropped` missing, as PickleCam drops frames."""
    ticks = [k for k in range(int(seconds * FPS) + 60) if k not in dropped]
    return np.array(ticks, dtype=float) / FPS


def _flight(start: np.ndarray, target: tuple[float, float], seconds: float) -> np.ndarray:
    """The velocity that takes a ball from `start` to land on `target` after `seconds`."""
    vx = (target[0] - start[0]) / seconds
    vy = (target[1] - start[1]) / seconds
    vz = (0.5 * G * seconds**2 - start[2]) / seconds
    return np.array([vx, vy, vz])


def _path(
    shots: list[Shot], end_s: float, times: np.ndarray, stands: Stands
) -> tuple[np.ndarray, list[tuple[float, str, Any]], float]:
    """Ball positions (x, y, height) at `times` after the serve, NaN before the serve and once
    the ball is dead, the true events as (second, kind, detail), and the second it died."""
    first = shots[0]
    pos = np.array([*stands[first.player], HIT_HEIGHT_FT])
    vel = _flight(pos, first.target, first.flight_s)
    t = first.t
    queue = list(shots[1:])
    out = np.full((len(times), 3), np.nan)
    step = 1e-3
    events: list[tuple[float, str, Any]] = [(first.t, "hit", first.player)]
    k = int(np.searchsorted(times, t))
    while t < end_s:
        while k < len(times) and times[k] <= t:
            out[k] = pos
            k += 1
        if queue and t >= queue[0].t:
            shot = queue.pop(0)
            vel = _flight(pos, shot.target, shot.flight_s)
            events.append((t, "hit", shot.player))
        before = pos.copy()
        vel = vel + np.array([0.0, 0.0, -G]) * step
        pos = pos + vel * step
        t += step
        if (before[1] - 22) * (pos[1] - 22) < 0 and pos[2] < NET_TOP_FT:
            events.append((t, "net", None))
            return out, events, t
        if pos[2] <= 0:
            pos[2] = 0.0
            vel = np.array([vel[0] * FRICTION, vel[1] * FRICTION, -vel[2] * RESTITUTION])
            events.append((t, "bounce", (float(pos[0]), float(pos[1]))))
    return out, events, end_s


def play(
    shots: list[Shot],
    *,
    seconds: float,
    hidden_around_hits: int = 4,
    rally_end_late_s: float = 3.0,
    serve_late_frames: int = -10,
    stands: Stands = STANDS,
) -> Played:
    """Play `shots` and return the files the events stage reads, and the truth. The players stand
    at `stands`.

    The rally in events.json starts `serve_late_frames` after the real serve, so before it by
    default, and ends
    `rally_end_late_s` after the ball dies, as the serve-rule rally end runs late (K8)."""
    cam = camera()
    size = (cam.image_size.width, cam.image_size.height)
    times = frame_times(LEAD_S + seconds + rally_end_late_s + 1.0)
    serve_t = LEAD_S
    positions, events, dead_s = _path(shots, seconds, times - serve_t, stands)
    truth = Truth()

    def frame_of(at: float) -> int:
        return int(np.argmin(np.abs(times - (serve_t + at))))

    for at, kind, what in events:
        if kind == "hit":
            truth.hits.append((frame_of(at), what))
        elif kind == "bounce":
            truth.bounces.append((frame_of(at), what))
        else:
            truth.net = frame_of(at)

    pixels = np.full((len(times), 2), np.nan)
    seen: np.ndarray = np.asarray(np.isfinite(positions).all(axis=1), dtype=bool)
    pixels[seen] = court_to_image(cam, positions[seen], video_size=size)
    hidden = np.zeros(len(times), bool)
    for frame, _ in truth.hits:
        hidden[max(0, frame - hidden_around_hits) : frame + hidden_around_hits + 1] = True
    rows = []
    for k, t in enumerate(times):
        visible = bool(seen[k] and not hidden[k])
        x, y = (float(pixels[k, 0]), float(pixels[k, 1])) if visible else (None, None)
        rows.append(
            BallRow(
                frame=k,
                t=float(t),
                x=x,
                y=y,
                visible=visible,
                conf=0.9 if visible else 0.4,
                interpolated=False,
                peaks=[],
            )
        )
    frames = FRAMES.table(
        [
            FrameRow(frame=k, t=float(t), dropped_before=0, duplicate=False)
            for k, t in enumerate(times)
        ]
    )
    start = frame_of(0.0) + serve_late_frames
    end = frame_of(dead_s) + int(rally_end_late_s * FPS)
    return Played(
        frames=frames,
        ball=BALL.table(rows),
        players=_players(times, positions, truth, cam, stands),
        log=rally_log(times, start, end, server=shots[0].player),
        truth=truth,
        cam=cam,
    )


def _players(
    times: np.ndarray, ball: np.ndarray, truth: Truth, cam: CameraCalibration, stands: Stands
) -> pa.Table:
    """Each player standing still, sampled every 0.1 s. The hitter's wrist is at the ball at
    the hit, and every other wrist hangs at the player's side."""
    size = (cam.image_size.width, cam.image_size.height)
    hit_at = {frame: player for frame, player in truth.hits}
    rows: list[PlayerRow] = []
    last = -1.0
    for k, t in enumerate(times):
        if t - last < 0.1 - 1e-6:
            continue
        last = t
        for track, (player, (x, y)) in enumerate(stands.items()):
            feet, head = court_to_image(cam, np.array([[x, y, 0.0], [x, y, 5.6]]), video_size=size)
            wrist = court_to_image(cam, np.array([[x + 1.0, y, WRIST_FT]]), video_size=size)[0]
            for frame, hitter in hit_at.items():
                if hitter == player and abs(times[frame] - t) <= 0.051:
                    wrist = court_to_image(cam, ball[frame][None], video_size=size)[0]
            width = (feet[1] - head[1]) * 0.4
            keypoints = [(0.0, 0.0, 0.0)] * KEYPOINTS
            keypoints[9] = (float(wrist[0]), float(wrist[1]), 0.9)
            keypoints[10] = (float(wrist[0]), float(wrist[1]), 0.9)
            rows.append(
                PlayerRow(
                    frame=k,
                    t=float(t),
                    player_id=player,  # type: ignore[arg-type]
                    track_id=track,
                    team="A" if player in ("p1", "p2") else "B",
                    box=(
                        float(feet[0] - width / 2),
                        float(head[1]),
                        float(feet[0] + width / 2),
                        float(feet[1]),
                    ),
                    keypoints=keypoints,
                    foot_court=(x, y),
                    estimated_foot=False,
                    conf=0.9,
                    foot_conf=0.9,
                )
            )
    return players_table(rows)


def rally_log(times: np.ndarray, start: int, end: int, *, server: str = "p1") -> EventLog:
    """events.json as the rallies stage writes it: one game, one rally, no events."""
    end = min(end, len(times) - 2)
    receiver = "p3" if server in ("p1", "p2") else "p1"
    rally = {
        "id": "g1_r1",
        "start_t": float(times[start]),
        "end_t": float(times[end]),
        "start_frame": start,
        "end_frame": end,
        "serve": {"server": server, "side": "right", "receiver": receiver, "conf": 0.8},
        "winner_team": "B",
        "winner_source": "next_serve",
        "replay": False,
        "end_reason": None,
        "reviewed": False,
        "conf": 0.8,
        "events": [],
    }
    return EventLog.model_validate(
        {
            "schema": "dinkdata.events/v3",
            "video": {
                "id": VIDEO_ID,
                "fps_nominal": FPS,
                "frames": f"videos/{VIDEO_ID}.frames.parquet",
                "dropped_frames": 1,
            },
            "camera": None,
            "players": [
                {
                    "id": p,
                    "team": "A" if p in ("p1", "p2") else "B",
                    "label": f"Player {p[1]}",
                    "crop": None,
                }  # fmt: skip
                for p in ("p1", "p2", "p3", "p4")
            ],
            "segments": [
                {
                    "type": "game",
                    "start_frame": 0,
                    "end_frame": len(times) - 1,
                    "start_t": 0.0,
                    "end_t": float(times[-1]),
                    "conf": 0.8,
                }
            ],
            "games": [
                {
                    "id": "g1",
                    "start_frame": 0,
                    "end_frame": len(times) - 1,
                    "start_t": 0.0,
                    "end_t": float(times[-1]),
                    "rallies": [rally],
                }
            ],
        }
    )


def write_run(folder: Path, played: Played, *, players: bool = True) -> Path:
    """The run folder the events stage reads: the rallies stage's game log and its copy,
    ball.parquet and players.parquet."""
    folder.mkdir(parents=True, exist_ok=True)
    dump(played.log, folder / "events.json")
    dump(played.log, folder / "rallies_stage.json")
    BALL.write(played.ball, folder / "ball.parquet")
    if players:
        write_players(played.players, folder / "players.parquet")
    return folder


SERVE_RETURN_THIRD_NET = [
    Shot("p1", 0.0, (6.0, 9.0), 1.1),
    Shot("p3", 1.35, (8.0, 34.0), 1.0),
    Shot("p1", 2.7, (12.0, 20.0), 0.7),
]
"""p1 serves into the far left box, p3 returns deep, and p1's third shot goes into the net."""
