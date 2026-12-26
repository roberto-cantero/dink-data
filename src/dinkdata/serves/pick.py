"""The rally's winner from two answers: the ball's and the serves' (DESIGN 6.8, 6.9).

The events stage has the ball's winner and how sure it is. The rallies stage wrote the serves'
winner to the game log. `pick_winner` picks between them and gives the rally's new `conf`. It
reads only what the run saw, and no score (ADR 0019).

Who decides. When only one side names a winner, that side does. When both do, the ball decides
if it is sure. With `first="serves"`, the serves go before a sure ball on rallies they settle
clearly. Dev numbers choose the order (#272).

The rally's `conf`:

| Case | `conf` |
|---|---|
| Neither side names a winner, or only the serves do | The rally's own |
| Only the ball does | The lower of the rally's own and the ball's |
| Both agree | The rally's own, or the ball's when that is higher, but then at most `serve.conf` |
| They disagree | The picked side's times (1 - the other side's), at most the rally's own |

The rally's own `conf` also covers the serving team, which the ball can't confirm. The game log
doesn't keep how sure the serving team is, so `serve.conf` stands in for it. That is how sure the
server is, which is usually no higher. So the ball lifts the rally no higher than `serve.conf`.
"""

from dataclasses import dataclass
from typing import Literal

from dinkdata.contracts.common import Team
from dinkdata.contracts.game_log import Rally
from dinkdata.contracts.games import KNOWN_SERVER_CONF
from dinkdata.serves.sequence import RULES_CONF, Winner


@dataclass(frozen=True)
class WinnerRule:
    """The settings of `pick_winner`. #272 chooses them on dev, so none has a default."""

    first: Literal["ball", "serves"]
    """Who decides when a sure ball and clearly settled serves disagree."""
    ball_min_conf: float
    """The ball is sure from this confidence up."""
    clear_gap_s: float
    """The longest time from a rally's end to the next serve that still settles it clearly. In a
    longer gap the run may have missed a serve."""


def pick_winner(
    rally: Rally,
    after: Rally | None,
    *,
    ball_team: Team | None,
    ball_conf: float,
    rule: WinnerRule,
) -> Winner:
    """The rally's winner, its source and the rally's new `conf`.

    `rally` holds the serves' answer, as the rallies stage wrote it. `after` is the next rally of
    the same game, or None for the game's last. `ball_team` is None when the ball names no
    winner, and `ball_conf` then doesn't matter.

    Raises ValueError when the rally's winner didn't come from the serves, as when the events
    stage reads back a game log it has already written.
    """
    if rally.winner_source not in (None, "next_serve"):
        raise ValueError(f"{rally.id}: its winner is from {rally.winner_source}, not the serves")
    serves = Winner(rally.winner_team, rally.winner_source, rally.conf)
    if ball_team is None or rally.replay:
        return serves
    if serves.team is None:
        return Winner(ball_team, "ball", min(serves.conf, ball_conf))

    serves_go_first = rule.first == "serves" and _settles_clearly(rally, after, rule.clear_gap_s)
    ball_decides = ball_conf >= rule.ball_min_conf and not serves_go_first
    if ball_team == serves.team:
        conf = max(serves.conf, min(ball_conf, rally.serve.conf))
    elif ball_decides:
        conf = min(serves.conf, ball_conf * (1 - serves.conf))
    else:
        conf = serves.conf * (1 - ball_conf)
    return (
        Winner(ball_team, "ball", conf)
        if ball_decides
        else Winner(serves.team, serves.source, conf)
    )


def _settles_clearly(rally: Rally, after: Rally | None, max_gap_s: float) -> bool:
    """Whether the next serve shows the winner and nothing the run saw puts that in doubt.

    A `conf` over RULES_CONF means that the next serve settled the rally and that the serving team
    was sure. Both servers must be known, and the next serve must come soon after the rally."""
    return (
        after is not None
        and rally.conf > RULES_CONF
        and min(rally.serve.conf, after.serve.conf) >= KNOWN_SERVER_CONF
        and after.start_t - rally.end_t <= max_gap_s
    )
