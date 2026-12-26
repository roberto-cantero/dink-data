"""The highlights faults of the smoke test's bucket, and the rows they must give.

Every clip holds its run rally and ends before the run's next serve, as the loader requires.

V1's clips: the matched first rally passes. The run ends the second rally 0.8 s late, so the
rally rows don't pair it, but its clip is judged on the gold rally it overlaps and holds all of
it, so it passes. The clip of the run game at 21 to 29 s is outside gold, and the clip inside
the unfinished gold game counts nowhere.

V2's clips: both clips of the event gold game pass. In the rally gold game, the first clip
starts at the run's serve, after the gold serve, and fails. The second rally has two clips: p1's
passes and p3's runs into the next gold serve. The run's third rally is a short piece of the
gold rally at 121 to 129 s, so its clip misses most of that rally and fails.

The run picked V2's first clip for a winner. An opponent touched that rally's last shot, so gold has
no winner there, and none anywhere else to find. The clip holds its whole rally.
"""

from tests.eval.bucket import RUN, V1, V2, Bucket
from tests.eval.clips import highlights


def add_highlight_faults(bucket: Bucket) -> None:
    v1 = highlights(
        V1, ("g1_r1", 0.5, 9.5), ("g1_r2", 10.5, 20.3), ("g2_r1", 20.5, 29.5), ("g3_r1", 30.5, 39.5)
    )
    p1 = highlights(
        V2,
        ("g1_r1", 0.5, 9.5),
        ("g1_r2", 10.5, 19.5),
        ("g2_r1", 101.1, 109.2),
        ("g2_r2", 110.5, 119.5),
        ("g2_r3", 123.5, 126.5),
    )
    p3 = highlights(V2, ("g2_r2", 110.5, 121.5), player="p3")
    p1.reels[0].clips[0].reasons = ["winner"]
    v2 = p1.model_copy(update={"reels": [*p1.reels, *p3.reels]})
    for video_id, clips in ((V1, v1), (V2, v2)):
        data = clips.model_dump(mode="json", by_alias=True)
        bucket.write_json(f"runs/{RUN}/{video_id}/highlights.json", data)


HIGHLIGHT_TABLE = """\
| highlights | clips_with_whole_rally | 0.625 (0.25 to 1), n=8 | 1 (1 to 1), n=2 \
| 0.5 (0.25 to 1), n=6 |
| highlights | outside_gold_games | 1 (0 to 2), n=2 | 1 (1 to 1), n=1 | 0 (0 to 0), n=1 |
| highlights | winner_clips_right | 0 (0 to 0), n=1 | not measured | 0 (0 to 0), n=1 |
| highlights | winners_found | not measured | not measured | not measured |
| highlights | winner_clips_with_whole_rally | 1 (1 to 1), n=1 | not measured | 1 (1 to 1), n=1 |
"""

_NO_CLIP = "dtl_low: no winner or ace clip is in a game with full-event gold"
_NO_WINNER = "gold has no winner or ace"
HIGHLIGHT_NOTE = (
    "Winner and ace clips in games with full-event gold: 1. Gold can't judge 0 of them, so "
    "winner_clips_right leaves those out."
)
HIGHLIGHT_REASONS = f"""\
- highlights winner_clips_right: {_NO_CLIP}
- highlights winners_found: {_NO_WINNER}
- highlights winners_found: dtl_low: {_NO_WINNER}
- highlights winners_found: diagonal: {_NO_WINNER}
- highlights winner_clips_with_whole_rally: {_NO_CLIP}
"""


def _not_measured(setup: str, metric: str, reason: str) -> tuple:
    return (setup, "highlights", metric, None, None, None, 0, "not_measured", reason)


HIGHLIGHT_ROWS = [
    ("all", "highlights", "clips_with_whole_rally", 5 / 8, 1 / 4, 1, 8, "ok", None),
    ("dtl_low", "highlights", "clips_with_whole_rally", 1, 1, 1, 2, "ok", None),
    ("diagonal", "highlights", "clips_with_whole_rally", 3 / 6, 1 / 4, 1, 6, "ok", None),
    ("all", "highlights", "outside_gold_games", 1, 0, 2, 2, "ok", None),
    ("dtl_low", "highlights", "outside_gold_games", 1, 1, 1, 1, "ok", None),
    ("diagonal", "highlights", "outside_gold_games", 0, 0, 0, 1, "ok", None),
    ("all", "highlights", "winner_clips_right", 0, 0, 0, 1, "ok", None),
    _not_measured("dtl_low", "winner_clips_right", _NO_CLIP),
    ("diagonal", "highlights", "winner_clips_right", 0, 0, 0, 1, "ok", None),
    _not_measured("all", "winners_found", _NO_WINNER),
    _not_measured("dtl_low", "winners_found", f"dtl_low: {_NO_WINNER}"),
    _not_measured("diagonal", "winners_found", f"diagonal: {_NO_WINNER}"),
    ("all", "highlights", "winner_clips_with_whole_rally", 1, 1, 1, 1, "ok", None),
    _not_measured("dtl_low", "winner_clips_with_whole_rally", _NO_CLIP),
    ("diagonal", "highlights", "winner_clips_with_whole_rally", 1, 1, 1, 1, "ok", None),
]
"""The CSV rows, as test_smoke.py lists them. The share pools V1's game (2 of 2 clips) and
V2's games (2 of 2 and 1 of 4). The outside count's `n` is the videos with a highlights.json."""
