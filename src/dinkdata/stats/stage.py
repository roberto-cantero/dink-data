"""The stats stage of `dink run` (DESIGN 5, stage 10). Owner: Robby.

It reads the final events.json, after the events stage, and writes stats.json. For the rule that
leaves out a team's serve stats (`dinkdata.stats.serve_ends`) it also takes the camera's framing
from the calibration, and each team's half from the players' feet in players.parquet, as the
events stage does. Without players.parquet no end is known, so serve stats ship only on a framing
where both ends pass. It takes paths, so it needs no import from the player stages, which need
the `cv` extra.
"""

from collections.abc import Callable
from pathlib import Path

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.common import dump, load
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.players import read_players
from dinkdata.contracts.stats import Stats
from dinkdata.court.framing import framing
from dinkdata.events.wrists import Wrists
from dinkdata.stats.compute import compute_stats
from dinkdata.stats.serve_ends import ServeView, teams_without_serve_stats
from dinkdata.stats.shots import counted_rallies

STATS_FILE = "stats.json"


def run_stats(
    events: Path,
    out: Path,
    *,
    run_id: str,
    camera: CameraCalibration,
    players: Path,
    log: Callable[[str], None] = print,
) -> Stats:
    """Write stats.json to `out` from the game log at `events`, the calibration behind it and the
    `players` path of players.parquet, which may be missing."""
    game_log = load(EventLog, events)
    view = serve_view(game_log, camera, players)
    stats = compute_stats(game_log, run_id, view)
    dump(stats, out)
    shipped = sum(s.shipped for s in stats.stats)
    log(f"stats: {shipped} of {len(stats.stats)} stats shipped")
    for game in game_log.games:
        for team in sorted(teams_without_serve_stats(counted_rallies(game), view)):
            log(
                f"stats: {game.id} team {team} gets no serve stats, from the end it serves from "
                f"with framing {view.framing}"
            )
    return stats


def serve_view(log: EventLog, camera: CameraCalibration, players: Path) -> ServeView:
    """The camera's framing, and each team's half in every rally where the feet show it."""
    if not players.exists():
        return ServeView(framing(camera), {})
    feet = Wrists(read_players(players))
    halves = {
        r.id: found
        for g in log.games
        for r in g.rallies
        if (found := feet.halves(r.start_t, r.end_t)) is not None
    }
    return ServeView(framing(camera), halves)
