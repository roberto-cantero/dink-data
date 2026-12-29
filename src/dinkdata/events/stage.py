"""The events stage of `dink run` (DESIGN 5, 6.7 and 6.8). Owner: Robby.

`run_events` reads the rallies stage's events.json, ball.parquet and, when it is there,
players.parquet. It writes every candidate to candidates.parquet, then decodes each rally and
writes events.json again with its events and end reason. Each rally keeps its start, end and
`conf` from the rallies stage, so running this stage again gives the same file.

A trained spotter finds the candidates (`trained`) and judges only the frames of the rallies. The
rule spotter (`spot`) finds them when the run asks for `rules`.

Without players.parquet every hitter is null, with a lower `conf`. Without a camera nothing
maps to the floor, so every bounce has a null `court_xy` and `in`, nothing is at the net, and
`out`, `double_bounce` and `unreturned` can't be told. Both files are validated as they are
written.
"""

from collections.abc import Callable
from pathlib import Path

import pyarrow as pa

from dinkdata.contracts.ball import BALL
from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.candidates import CANDIDATES
from dinkdata.contracts.common import dump, load
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.players import read_players
from dinkdata.contracts.tables import column
from dinkdata.court.floor import VideoSize
from dinkdata.events.decode import Decoder, Scene, decode_greedy
from dinkdata.events.place import map_bounces
from dinkdata.events.spot import candidates_table, spot
from dinkdata.events.trained import TrainedSpotter
from dinkdata.events.view import CourtView
from dinkdata.events.wrists import Wrists
from dinkdata.players.stage import BALL_FILE, EVENTS_FILE, PLAYERS_FILE

CANDIDATES_FILE = "candidates.parquet"


def run_events(
    out: Path,
    frames: pa.Table,
    camera: CameraCalibration | None,
    *,
    video_size: VideoSize | None = None,
    decoder: Decoder = decode_greedy,
    spotter: TrainedSpotter | None = None,
    log: Callable[[str], None] = print,
) -> EventLog:
    """Write `out`/candidates.parquet and fill `out`/events.json. Returns the new game log.

    `video_size` is needed without a camera, to size the ball from the video's height. With a
    camera it must be the calibration's size, so the decoder and `map_bounces` place every
    bounce with the same numbers. Without a `spotter` the rules find the candidates."""
    if camera is not None:
        calibrated = (camera.image_size.width, camera.image_size.height)
        if video_size not in (None, calibrated):
            raise ValueError(
                f"the video is {video_size[0]}x{video_size[1]} but {camera.camera_id} is "
                f"calibrated at {calibrated[0]}x{calibrated[1]}"
            )
        video_size = calibrated
    elif video_size is None:
        raise ValueError("without a camera, pass the video's size")
    rallies = load(EventLog, out / EVENTS_FILE)
    ball = BALL.read(out / BALL_FILE)
    players_path = out / PLAYERS_FILE
    wrists = Wrists(read_players(players_path)) if players_path.exists() else None
    view = CourtView(camera, video_size)

    if spotter is None:
        candidates = spot(ball, view, wrists)
    else:
        spans = [(r.start_frame, r.end_frame) for g in rallies.games for r in g.rallies]
        candidates = spotter.spot(ball, view, wrists, spans)
    CANDIDATES.write(candidates_table(candidates), out / CANDIDATES_FILE)

    times = column(frames, "t")
    games = []
    for game in rallies.games:
        decoded = []
        for rally in game.rallies:
            halves = None
            if wrists is not None and camera is not None:
                halves = wrists.halves(rally.start_t, rally.end_t)
            scene = Scene(view, times, halves, players=wrists is not None)
            decoded.append(decoder(rally, candidates, scene))
        games.append(game.model_copy(update={"rallies": decoded}))
    log_out = rallies.model_copy(update={"games": games})
    if camera is not None:
        log_out = map_bounces(log_out, camera)
    log_out = EventLog.model_validate(log_out.model_dump(by_alias=True))
    dump(log_out, out / EVENTS_FILE)

    events = sum(len(r.events) for g in log_out.games for r in g.rallies)
    ended = sum(r.end_reason is not None for g in log_out.games for r in g.rallies)
    count = sum(len(g.rallies) for g in log_out.games)
    notes = []
    if wrists is None:
        notes.append("no players.parquet, so hitters are null")
    elif spotter is not None and spotter.hitter is None:
        notes.append("this spotter was trained without the players, so it names only the server")
    if camera is None:
        notes.append("no camera, so bounces aren't placed")
    log(
        f"events: {len(candidates)} candidates, {events} events in {count} rallies, "
        f"{ended} with an end reason" + "".join(f"; {n}" for n in notes)
    )
    return log_out
