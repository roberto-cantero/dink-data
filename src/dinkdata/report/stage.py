"""The report stage of `dink run` (DESIGN 5, stage 11). Owner: Robby.

It reads the final events.json, stats.json and the photo crops, and writes report.html.
"""

from collections.abc import Callable
from datetime import date
from pathlib import Path

from dinkdata.contracts.common import PlayerId, load
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.stats import Stats
from dinkdata.report.build import render_report

REPORT_FILE = "report.html"


def run_report(
    events: Path,
    stats: Path,
    out: Path,
    *,
    recorded_on: date | None,
    log: Callable[[str], None] = print,
) -> None:
    """Write the report to `out` from the game log at `events` and the stats at `stats`.

    The game log names each photo crop relative to its own folder.
    """
    game_log = load(EventLog, events)
    photos: dict[PlayerId, bytes] = {
        p.id: (events.parent / p.crop).read_bytes() for p in game_log.players if p.crop
    }
    html = render_report(game_log, load(Stats, stats), photos, recorded_on)
    out.write_text(html, encoding="utf-8")
    log(f"report: {len(game_log.games)} games")
