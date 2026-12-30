"""The events stage of `dink run` (DESIGN 5, 6.7 and 6.8). Owner: Robby.

`run_events` reads the rallies stage's own copy of its game log, ball.parquet and, when it is
there, players.parquet. It writes every candidate to candidates.parquet, then decodes each rally
and writes events.json with its events and end reason. It never reads events.json or changes the
copy, so running this stage again gives the same files.

A trained spotter finds the candidates (`trained`). It judges the frames of the rallies and a few
before each start. A clear serve there becomes the rally's start (`early_serve`). Each rally keeps
its end from the rallies stage.

Each rally also keeps the serves' winner and its `conf`, unless `run_events` gets a `WinnerRule`.
Then `pick_winner` weighs the ball's winner against the serves' (DESIGN 6.9). `dink run` passes
`WINNER_RULE`.

Without players.parquet every hitter is null, with a lower `conf`. Without a camera nothing
maps to the floor, so every bounce has a null `court_xy` and `in`, and `out`, `double_bounce` and
`unreturned` can't be told. The spotter can still see a net touch in the ball's motion. Both files
are validated as they are written.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import pyarrow as pa

from dinkdata.contracts.ball import BALL
from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.candidates import CANDIDATES
from dinkdata.contracts.common import dump, load
from dinkdata.contracts.game_log import EventLog, Rally
from dinkdata.contracts.players import read_players
from dinkdata.contracts.tables import column
from dinkdata.court.floor import VideoSize
from dinkdata.events.candidate import Candidate, candidates_table
from dinkdata.events.decode import Scene
from dinkdata.events.early_serve import SEARCH, ServeSearch, start_at_serves
from dinkdata.events.flight import Flights, WallRule
from dinkdata.events.place import map_bounces
from dinkdata.events.trained import Span, TrainedSpotter
from dinkdata.events.view import CourtView
from dinkdata.events.viterbi import Reading, read_rally
from dinkdata.events.wrists import Wrists
from dinkdata.players.stage import BALL_FILE, EVENTS_FILE, PLAYERS_FILE, RALLIES_FILE
from dinkdata.serves.pick import WinnerRule, pick_winner

CANDIDATES_FILE = "candidates.parquet"


def run_events(
    out: Path,
    frames: pa.Table,
    camera: CameraCalibration | None,
    *,
    spotter: TrainedSpotter,
    video_size: VideoSize | None = None,
    search: ServeSearch = SEARCH,
    winner_rule: WinnerRule | None = None,
    wall_rule: WallRule | None = None,
    log: Callable[[str], None] = print,
) -> EventLog:
    """Write `out`/candidates.parquet and `out`/events.json. Returns the new game log.

    `video_size` is needed without a camera, to size the ball from the video's height. With a
    camera it must be the calibration's size, so the decoder and `map_bounces` place every
    bounce with the same numbers.

    With a `winner_rule`, `pick_winner` gives each rally's winner, its source and its `conf`.
    Without one they stay as the rallies stage wrote them.

    With a `wall_rule`, the ball's flight can give an end reason when its last touch has no place
    on the floor (#352). Without one that end stays empty. `dink run` passes none until dev has
    checked it (#355)."""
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
    copy = out / RALLIES_FILE
    if not copy.exists():
        raise FileNotFoundError(f"{copy} is missing. Run the rallies stage again to write it")
    original = load(EventLog, copy)
    ball = BALL.read(out / BALL_FILE)
    players_path = out / PLAYERS_FILE
    wrists = Wrists(read_players(players_path)) if players_path.exists() else None
    view = CourtView(camera, video_size)

    flights = None if wall_rule is None else Flights(ball, view, wall_rule)

    times = column(frames, "t")

    def spot(spans: Sequence[Span]) -> list[Candidate]:
        return spotter.spot(ball, view, wrists, spans)

    found = [r.start_frame for g in original.games for r in g.rallies]
    rallies, candidates = start_at_serves(original, spot, times, search)
    CANDIDATES.write(candidates_table(candidates), out / CANDIDATES_FILE)

    moved = sum(
        r.start_frame != start
        for r, start in zip((r for g in rallies.games for r in g.rallies), found, strict=True)
    )
    games = []
    for game, as_found in zip(rallies.games, original.games, strict=True):
        readings = []
        for rally in game.rallies:
            halves = None
            if wrists is not None and camera is not None:
                halves = wrists.halves(rally.start_t, rally.end_t)
            scene = Scene(view, times, halves, wrists is not None, flights)
            readings.append(read_rally(rally, candidates, scene))
        decoded = [reading.rally for reading in readings]
        if winner_rule is not None:
            decoded = _with_winners(readings, as_found.rallies, winner_rule)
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
    elif spotter.hitter is None:
        notes.append("this spotter was trained without the players, so it names only the server")
    if camera is None:
        notes.append("no camera, so bounces aren't placed")
    if winner_rule is not None:
        notes.append(f"winners picked with {winner_rule}")
    if wall_rule is not None:
        notes.append(f"ends at a wall read with {wall_rule}")
    log(
        f"events: {len(candidates)} candidates, {events} events in {count} rallies, "
        f"{ended} with an end reason, {moved} started earlier" + "".join(f"; {n}" for n in notes)
    )
    return log_out


def _with_winners(
    readings: Sequence[Reading], found: Sequence[Rally], rule: WinnerRule
) -> list[Rally]:
    """One game's decoded rallies with the winners that `rule` picks.

    `found` is the same rallies as the rallies stage wrote them. Every pick reads the serves' answer
    and the next serve there, never a rally that was already picked. The gap to the next serve is
    also the rallies stage's, even when that serve's start has moved since (`start_at_serves`). So
    `clear_gap_s` means the same whatever the search for earlier serves does.
    """
    picked = []
    for reading, rally, after in zip(readings, found, [*found[1:], None], strict=True):
        ball = reading.winner
        winner = pick_winner(
            rally,
            after,
            ball_team=None if ball is None else ball.team,
            ball_conf=0.0 if ball is None else ball.conf,
            rule=rule,
        )
        update = {
            "winner_team": winner.team,
            "winner_source": winner.source,
            "conf": winner.conf,
        }
        picked.append(reading.rally.model_copy(update=update))
    return picked
