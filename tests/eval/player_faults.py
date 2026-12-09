"""The partner-identity faults of the smoke test's bucket, and the rows they must give.

The run's players.parquet shows a serve formation before every gold serve. Team A stands near
on V1 and far on both games of V2. The run of V1 gives its one matched rally to p1's partner, a
near serve, so near partner identity is 0 on V1. V2's matched serves are all right: two far
serves by p1 in the event gold game and two near serves by p3 in the rally gold game.
"""

from dinkdata.contracts.players import write_players
from tests.eval.bucket import RUN, V1, V2, Bucket
from tests.eval.formations import formations


def add_player_faults(bucket: Bucket) -> None:
    tables = {
        V1: formations((1, "near"), (11, "near")),
        V2: formations((1, "far"), (11, "far"), (101, "near"), (111, "near"), (121, "near")),
    }
    for video_id, table in tables.items():
        path = bucket.store.root / f"runs/{RUN}/{video_id}/players.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_players(table, path)


FAR_REASON = "dtl_low: no matched rally with the serving team far"
PLAYER_TABLE = """\
| players | partner_identity_near | 0.667 (0 to 1), n=3 | 0 (0 to 0), n=1 | 1 (1 to 1), n=2 |
| players | partner_identity_far | 1 (1 to 1), n=2 | not measured | 1 (1 to 1), n=2 |
"""
PLAYER_REASONS = f"- players partner_identity_far: {FAR_REASON}\n"

PLAYER_ROWS = [
    ("all", "players", "partner_identity_near", 2 / 3, 0, 1, 3, "ok", None),
    ("dtl_low", "players", "partner_identity_near", 0, 0, 0, 1, "ok", None),
    ("diagonal", "players", "partner_identity_near", 1, 1, 1, 2, "ok", None),
    ("all", "players", "partner_identity_far", 1, 1, 1, 2, "ok", None),
    ("dtl_low", "players", "partner_identity_far", None, None, None, 0, "not_measured", FAR_REASON),
    ("diagonal", "players", "partner_identity_far", 1, 1, 1, 2, "ok", None),
]
"""The CSV rows, as test_smoke.py lists them."""
