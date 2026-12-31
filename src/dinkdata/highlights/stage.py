"""The highlights stage of `dink run` (DESIGN 5, stage 12; 6.12). Owner: Marti.

It reads the final events.json, after the events stage, so the reels cut the rallies the rest of
the run sees. The selector picks each player's rallies, `build_highlights` turns the picks into
clips, and with `render` every reel becomes an MP4 under `reels/`, with the player's photo crop
on the title card and the marker on the floor under their feet, from players.parquet and the
camera's calibration.
"""

from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

from dinkdata.contracts.camera import CameraCalibration, check_log_camera
from dinkdata.contracts.common import dump, load
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.highlights import Highlights, Mp4, check_highlights
from dinkdata.contracts.players import read_players
from dinkdata.highlights.build import build_highlights
from dinkdata.highlights.markers import marker_tracks
from dinkdata.highlights.render import TitleCard, render_reel
from dinkdata.highlights.select import select_rallies
from dinkdata.players.stage import EVENTS_FILE, PLAYERS_FILE

HIGHLIGHTS_FILE = "highlights.json"
REELS = "reels"


def run_highlights(
    out: Path,
    camera: CameraCalibration,
    *,
    bucket_prefix: str,
    video: Path | None,
    card_date: date | None,
    log: Callable[[str], None] = print,
) -> Highlights:
    """Write `out`/highlights.json, and with a `video` every reel's MP4, from `out`/events.json
    and `out`/players.parquet. `bucket_prefix` is the run folder's path in the bucket, such as
    runs/<run_id>/<video_id>, for each MP4's path. Rendering raises when `camera` isn't the
    calibration events.json names, because the marker would sit off the point eval scores."""
    events = load(EventLog, out / EVENTS_FILE)
    highlights = build_highlights(select_rallies(events), events)
    if video is not None:
        if wrong := check_log_camera(events, camera):
            raise ValueError(
                f"{'; '.join(wrong)}. Run every stage again to render with this calibration"
            )
        players = read_players(out / PLAYERS_FILE)
        crops = {p.id: p.crop for p in events.players}
        number = {g.id: n for n, g in enumerate(events.games, start=1)}
        (out / REELS).mkdir(exist_ok=True)
        for reel in highlights.reels:
            crop = crops.get(reel.player_id)
            card = TitleCard(
                photo_crop=out / crop if crop else None,
                game_number=number[reel.game_id],
                date=card_date,
            )
            name = f"{REELS}/{reel.game_id}_{reel.player_id}.mp4"
            render_reel(
                video,
                reel,
                card,
                out / name,
                markers=marker_tracks(players, reel, camera=camera),
            )
            reel.mp4 = Mp4(path=f"{bucket_prefix}/{name}", rendered_at=datetime.now(UTC))
        log(f"highlights: rendered {len(highlights.reels)} reels")
    errors = check_highlights(highlights, events)
    if errors:
        raise ValueError("; ".join(errors))
    dump(highlights, out / HIGHLIGHTS_FILE)
    clips = sum(len(r.clips) for r in highlights.reels)
    log(f"highlights: {len(highlights.reels)} reels, {clips} clips")
    return highlights
