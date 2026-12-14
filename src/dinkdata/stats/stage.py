"""The stats stage of `dink run` (DESIGN 5, stage 10). Owner: Robby.

It reads the final events.json, after the events stage, and writes stats.json. Until the events
stage is built, the game log has rallies and no events, so most stats don't ship. It takes paths, so
it needs no import from the player stages, which need the `cv` extra.
"""

from collections.abc import Callable
from pathlib import Path

from dinkdata.contracts.common import dump, load
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.stats import Stats
from dinkdata.stats.compute import compute_stats

STATS_FILE = "stats.json"


def run_stats(events: Path, out: Path, *, run_id: str, log: Callable[[str], None] = print) -> Stats:
    """Write stats.json to `out` from the game log at `events`."""
    stats = compute_stats(load(EventLog, events), run_id)
    dump(stats, out)
    shipped = sum(s.shipped for s in stats.stats)
    log(f"stats: {shipped} of {len(stats.stats)} stats shipped")
    return stats
