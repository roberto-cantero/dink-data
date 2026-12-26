"""The partner-identity faults of the smoke test's bucket, and the rows they must give.

The run's players.parquet shows a serve formation before every gold serve. Team A stands near on V1
and far on both games of V2. The run of V1 gives the first of p1's two near serves to the partner
and the second to p1. That is a switch in the middle of the game, so one of the two is wrong. V2's
matched serves are all right: two far serves by p1 in the event gold game and three near serves by
p3 and p4 in the rally gold game. Every run serve names its server, so no serve is unknown, and
every camera sees all four corners.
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
CUT_REASON = "no such gold game has a calibration with the framing corners_cut"
PLAYER_TABLE = """\
| players | partner_identity_near | 0.8 (0.5 to 1), n=5 | 0.5 (0.5 to 0.5), n=2 | 1 (1 to 1), n=3 |
| players | unknown_server_near | 0 (0 to 0), n=5 | 0 (0 to 0), n=2 | 0 (0 to 0), n=3 |
| players | partner_identity_far | 1 (1 to 1), n=2 | not measured | 1 (1 to 1), n=2 |
| players | unknown_server_far | 0 (0 to 0), n=2 | not measured | 0 (0 to 0), n=2 |
| players | partner_identity_near_all_corners | 0.8 (0.5 to 1), n=5 | 0.5 (0.5 to 0.5), n=2 \
| 1 (1 to 1), n=3 |
| players | unknown_server_near_all_corners | 0 (0 to 0), n=5 | 0 (0 to 0), n=2 | 0 (0 to 0), n=3 |
| players | partner_identity_far_all_corners | 1 (1 to 1), n=2 | not measured | 1 (1 to 1), n=2 |
| players | unknown_server_far_all_corners | 0 (0 to 0), n=2 | not measured | 0 (0 to 0), n=2 |
| players | partner_identity_near_corners_cut | not measured |  |  |
| players | unknown_server_near_corners_cut | not measured |  |  |
| players | partner_identity_far_corners_cut | not measured |  |  |
| players | unknown_server_far_corners_cut | not measured |  |  |
"""
PLAYER_REASONS = "".join(
    f"- players {metric}: {reason}\n"
    for metric, reason in [
        ("partner_identity_far", FAR_REASON),
        ("unknown_server_far", FAR_REASON),
        ("partner_identity_far_all_corners", FAR_REASON),
        ("unknown_server_far_all_corners", FAR_REASON),
        ("partner_identity_near_corners_cut", CUT_REASON),
        ("unknown_server_near_corners_cut", CUT_REASON),
        ("partner_identity_far_corners_cut", CUT_REASON),
        ("unknown_server_far_corners_cut", CUT_REASON),
    ]
)


def _near(metric: str) -> list:
    return [
        ("all", "players", metric, 4 / 5, 1 / 2, 1, 5, "ok", None),
        ("dtl_low", "players", metric, 1 / 2, 1 / 2, 1 / 2, 2, "ok", None),
        ("diagonal", "players", metric, 1, 1, 1, 3, "ok", None),
    ]


def _unknown_near(metric: str) -> list:
    return [
        ("all", "players", metric, 0, 0, 0, 5, "ok", None),
        ("dtl_low", "players", metric, 0, 0, 0, 2, "ok", None),
        ("diagonal", "players", metric, 0, 0, 0, 3, "ok", None),
    ]


def _far(metric: str, value: float) -> list:
    return [
        ("all", "players", metric, value, value, value, 2, "ok", None),
        ("dtl_low", "players", metric, None, None, None, 0, "not_measured", FAR_REASON),
        ("diagonal", "players", metric, value, value, value, 2, "ok", None),
    ]


def _cut(metric: str) -> list:
    return [("all", "players", metric, None, None, None, 0, "not_measured", CUT_REASON)]


PLAYER_ROWS = [
    *_near("partner_identity_near"),
    *_unknown_near("unknown_server_near"),
    *_far("partner_identity_far", 1),
    *_far("unknown_server_far", 0),
    *_near("partner_identity_near_all_corners"),
    *_unknown_near("unknown_server_near_all_corners"),
    *_far("partner_identity_far_all_corners", 1),
    *_far("unknown_server_far_all_corners", 0),
    *_cut("partner_identity_near_corners_cut"),
    *_cut("unknown_server_near_corners_cut"),
    *_cut("partner_identity_far_corners_cut"),
    *_cut("unknown_server_far_corners_cut"),
]
"""The CSV rows, as test_smoke.py lists them."""
