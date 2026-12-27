"""Synthetic highlights.json files for the highlights rows."""

from collections import defaultdict
from collections.abc import Sequence

from dinkdata.contracts.highlights import ClipReason, Highlights

ClipSpec = tuple[str, float, float]
"""A clip's run rally id, start_t and end_t."""


def highlights(
    video_id: str,
    *clips: ClipSpec,
    player: str = "p1",
    reasons: Sequence[ClipReason] = ("long_rally",),
) -> Highlights:
    """One reel per game for `player`, holding the clips of that game's rallies in order. Every
    clip has the same `reasons`."""
    by_game: dict[str, list[ClipSpec]] = defaultdict(list)
    for clip in sorted(clips, key=lambda c: c[1]):
        by_game[clip[0].split("_")[0]].append(clip)
    reels = [
        {
            "game_id": game,
            "player_id": player,
            "clips": [
                {
                    "id": f"{game}_{player}_c{n}",
                    "rally_id": rally_id,
                    "start_t": start_t,
                    "end_t": end_t,
                    "reasons": list(reasons),
                    "score": 1.0,
                }
                for n, (rally_id, start_t, end_t) in enumerate(specs, start=1)
            ],
            "mp4": None,
        }
        for game, specs in by_game.items()
    ]
    return Highlights.model_validate(
        {"schema": "dinkdata.highlights/v2", "video_id": video_id, "reels": reels}
    )
