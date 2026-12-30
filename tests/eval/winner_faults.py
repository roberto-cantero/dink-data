"""The rally-winner faults of the smoke test's bucket, and the rows they must give.

Each video's event gold game has two rallies served by p1, both won by team A, so the first is
settled and the second is the game's last. The runs name team A too. V2's rally gold game g1 has no
rule deviation, and V2's event gold game replaces it, so that game counts as one without
deviations. V1 has no rally gold, so its game is in neither deviation row.

V2's rally gold game g2 gets winners and a rule deviation. p3 wins the first serve of the game and
serves again, so it is settled. p3 then loses, and the partner p4 serves next although the serve
should pass to team A, which the labeller marks as `missed_side_out`. So the second rally can't be
settled by the serves, and the third is the game's last. The run matches all three and names team A
for the first two and nobody for the third, so only the second is right.

Every run rally has a `conf` of 1.0, so each winner the runs name is used. No run rally is false, so
the row with false rallies gives the same numbers as the used accuracy.
"""

import json

from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.rallies import RallyLabels
from tests.eval.bucket import RUN, V1, V2, Bucket

_GOLD = f"labels/gold-rallies/{V2}/marti/v1.json"
_RUN = f"runs/{RUN}/{V2}/events.json"


def add_winner_faults(bucket: Bucket) -> None:
    """Edit marti's rally gold of V2 and the run of V2 that add_rally_faults wrote."""
    gold = _read(bucket, _GOLD)
    game = gold["games"][1]
    calls = [("0-0-2", "B", []), ("1-0-2", "A", []), ("1-0-1", "A", ["missed_side_out"])]
    for rally, (score, winner, deviations) in zip(game["rallies"], calls, strict=True):
        rally["score_before"] = score
        rally["winner_team"] = winner
        rally["rule_deviations"] = [{"type": d, "conf": 1.0} for d in deviations]
    game["final_score"] = {"A": 0, "B": 1}
    RallyLabels.model_validate(gold)
    bucket.write_json(_GOLD, gold)

    run = _read(bucket, _RUN)
    for rally in run["games"][1]["rallies"][:2]:
        rally["winner_team"] = "A"
        rally["winner_source"] = "ball"
    EventLog.model_validate(run)
    bucket.write_json(_RUN, run)


def _read(bucket: Bucket, path: str) -> dict:
    return json.loads((bucket.store.root / path).read_text())


WINNER_TABLE = """\
| rally_winners | accuracy | 0.714 (0.333 to 1), n=7 | 1 (1 to 1), n=2 | 0.6 (0.333 to 1), n=5 |
| rally_winners | used_accuracy | 0.833 (0.5 to 1), n=6 | 1 (1 to 1), n=2 | 0.75 (0.5 to 1), n=4 |
| rally_winners | used_share | 0.857 (0.667 to 1), n=7 | 1 (1 to 1), n=2 | 0.8 (0.667 to 1), n=5 |
| rally_winners | used_accuracy_with_false_rallies | 0.833 (0.5 to 1), n=6 | 1 (1 to 1), n=2 \
| 0.75 (0.5 to 1), n=4 |
| rally_winners | settled_accuracy | 0.667 (0 to 1), n=3 | 1 (1 to 1), n=1 | 0.5 (0 to 1), n=2 |
| rally_winners | settled_share | 0.429 (0.333 to 0.5), n=7 | 0.5 (0.5 to 0.5), n=2 \
| 0.4 (0.333 to 0.5), n=5 |
| rally_winners | unsettled_accuracy | 1 (1 to 1), n=1 | not measured | 1 (1 to 1), n=1 |
| rally_winners | last_rally_accuracy | 0.667 (0 to 1), n=3 | 1 (1 to 1), n=1 | 0.5 (0 to 1), n=2 |
| rally_winners | games_with_deviations_accuracy | 0.333 (0.333 to 0.333), n=3 | not measured \
| 0.333 (0.333 to 0.333), n=3 |
| rally_winners | games_without_deviations_accuracy | 1 (1 to 1), n=2 | not measured \
| 1 (1 to 1), n=2 |
| games | boundaries_right | 1 (1 to 1), n=3 | 1 (1 to 1), n=1 | 1 (1 to 1), n=2 |
| games | missed_games | 0 (0 to 0), n=3 | 0 (0 to 0), n=1 | 0 (0 to 0), n=2 |
| games | extra_games | not measured | not measured | not measured |
"""

_NO_LABELS = "dtl_low: no game has rally gold, which records rule deviations"
_UNMEASURED = {
    "unsettled_accuracy": "dtl_low: no matched rally has the partner serving next",
    "games_with_deviations_accuracy": _NO_LABELS,
    "games_without_deviations_accuracy": _NO_LABELS,
}
"""Why V1's setup has no value: one matched rally is settled, the other is the game's last, and its
game has no rally gold."""

_NOT_COVERED = "no recording has gold over every game"
WINNER_REASONS = "".join(f"- rally_winners {m}: {why}\n" for m, why in _UNMEASURED.items()) + (
    f"- games extra_games: {_NOT_COVERED}\n"
    f"- games extra_games: dtl_low: {_NOT_COVERED}\n"
    f"- games extra_games: diagonal: {_NOT_COVERED}\n"
)
"""The reasons of the rally-winner rows, then of the game-boundary rows."""

_VALUES: list[tuple[str, tuple[float, float, float], int, tuple[float, float, float], int]] = [
    ("accuracy", (5 / 7, 1 / 3, 1), 2, (3 / 5, 1 / 3, 1), 5),
    ("used_accuracy", (5 / 6, 1 / 2, 1), 2, (3 / 4, 1 / 2, 1), 4),
    ("used_share", (6 / 7, 2 / 3, 1), 2, (4 / 5, 2 / 3, 1), 5),
    ("used_accuracy_with_false_rallies", (5 / 6, 1 / 2, 1), 2, (3 / 4, 1 / 2, 1), 4),
    ("settled_accuracy", (2 / 3, 0, 1), 1, (1 / 2, 0, 1), 2),
    ("settled_share", (3 / 7, 1 / 3, 1 / 2), 2, (2 / 5, 1 / 3, 1 / 2), 5),
    ("unsettled_accuracy", (1, 1, 1), 0, (1, 1, 1), 1),
    ("last_rally_accuracy", (2 / 3, 0, 1), 1, (1 / 2, 0, 1), 2),
    ("games_with_deviations_accuracy", (1 / 3, 1 / 3, 1 / 3), 0, (1 / 3, 1 / 3, 1 / 3), 3),
    ("games_without_deviations_accuracy", (1, 1, 1), 0, (1, 1, 1), 2),
]
"""Metric, (value, lo, hi) over both videos, V1's `n` (its value is in `V1_VALUES`, or 1 when
it has any), then V2's (value, lo, hi) and `n`."""
V1_VALUES = {"settled_share": (1 / 2, 1 / 2, 1 / 2)}
"""V1's game settles its first rally, and its second is the game's last."""

WINNER_ROWS = [
    row
    for metric, both, n1, v2, n2 in _VALUES
    for row in (
        ("all", "rally_winners", metric, *both, n1 + n2, "ok", None),
        ("dtl_low", "rally_winners", metric, *V1_VALUES.get(metric, (1, 1, 1)), n1, "ok", None)
        if n1
        else (
            "dtl_low",
            "rally_winners",
            metric,
            None,
            None,
            None,
            0,
            "not_measured",
            _UNMEASURED[metric],
        ),
        ("diagonal", "rally_winners", metric, *v2, n2, "ok", None),
    )
]
"""The CSV rows, as test_smoke.py lists them."""

GAME_ROWS = [
    *(
        (setup, "games", metric, value, value, value, n, "ok", None)
        for metric, value in (("boundaries_right", 1), ("missed_games", 0))
        for setup, n in (("all", 3), ("dtl_low", 1), ("diagonal", 2))
    ),
    *(
        (setup, "games", "extra_games", None, None, None, 0, "not_measured", reason)
        for setup, reason in (
            ("all", _NOT_COVERED),
            ("dtl_low", f"dtl_low: {_NOT_COVERED}"),
            ("diagonal", f"diagonal: {_NOT_COVERED}"),
        )
    ),
]
"""Every gold game's run game starts at gold's first serve and ends on gold's last rally. Gold
leaves both recordings 11 minutes or more uncovered, so extra games aren't judged."""
GAME_NOTES = (
    f"- {V1}: the extra-game row leaves it out, because gold leaves 13 minutes uncovered.\n"
    f"- {V2}: the extra-game row leaves it out, because gold leaves 11 minutes uncovered.\n"
)
