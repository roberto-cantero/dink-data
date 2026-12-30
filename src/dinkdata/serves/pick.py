"""The rally's winner from two answers: the ball's and the serves' (DESIGN 6.8, 6.9).

The events stage has the ball's winner and how sure it is. The rallies stage wrote the serves'
winner to the game log. `pick_winner` picks between them and gives the rally's new `conf`. It
reads only what the run saw, and no score (ADR 0019).

Who decides. When only one side names a winner, that side does. When both do, it depends on the
next serve. If it doesn't settle the rally, as when the partner serves, the ball decides, however
unsure it is. If it does, the ball decides only when it is sure. With `first="serves"`, the serves
go before a sure ball on rallies they settle clearly. `WINNER_RULE` does that, because it was right
more often on dev (#272).

The rally's `conf`:

| Case | `conf` |
|---|---|
| Neither side names a winner, or only the serves do | The rally's own |
| Only the ball does | The lower of the rally's own and the ball's |
| Both agree | The rally's own, or the ball's when that is higher, but then at most `serve.conf` |
| They disagree | The picked side's times (1 - the other side's) |

A ball that decides counts for no more than the rally's own `conf`, before that product too. So a
disagreement always lowers the rally's `conf`, with one exception: a ball at 0 that loses to the
serves leaves it as it was. A ball at 0 that decides puts it at 0.

The rally's own `conf` also covers the serving team, which the ball can't confirm. The game log
doesn't keep how sure the serving team is, so `serve.conf` stands in for it. That is how sure the
server is, which is usually no higher. So the ball lifts the rally no higher than `serve.conf`.
"""

from dataclasses import dataclass
from typing import Literal

from dinkdata.contracts.common import Team
from dinkdata.contracts.game_log import Rally
from dinkdata.contracts.games import KNOWN_SERVER_CONF
from dinkdata.serves.sequence import RULES_CONF, Winner, next_serve_settles


@dataclass(frozen=True)
class WinnerRule:
    """The settings of `pick_winner`. `WINNER_RULE` has the ones `dink run` uses."""

    first: Literal["ball", "serves"]
    """Who decides when a sure ball and clearly settled serves disagree."""
    ball_min_conf: float
    """The ball is sure from this confidence up. An unsure ball decides only where the serves
    can't."""
    clear_gap_s: float
    """The longest time from a rally's end to the next serve that still settles it clearly. In a
    longer gap the run may have missed a serve."""


WINNER_RULE = WinnerRule(first="serves", ball_min_conf=0.9, clear_gap_s=10.0)
"""The rule `dink run` uses. It was the best of 17 settings on the dev tuning games (#272)."""


def pick_winner(
    rally: Rally,
    after: Rally | None,
    *,
    ball_team: Team | None,
    ball_conf: float,
    rule: WinnerRule,
) -> Winner:
    """The rally's winner, its source and the rally's new `conf`.

    `rally` must hold the serves' answer as the rallies stage wrote it. `after` is the next rally
    of the same game, or None for the game's last. `ball_team` is None when the ball names no
    winner, and `ball_conf` then doesn't matter.

    Never pass a rally that already holds a picked winner. Its `conf` has changed, so a second
    pick can lower it again or name the other team. When the serves won the first time, the source
    is still `next_serve`, so nothing here can notice. The caller has to keep the serves' original
    answer for a second run.

    Raises ValueError when the rally's winner is from the ball or a label.
    """
    if rally.winner_source not in (None, "next_serve"):
        raise ValueError(f"{rally.id}: its winner is from {rally.winner_source}, not the serves")
    serves = Winner(rally.winner_team, rally.winner_source, rally.conf)
    if ball_team is None or rally.replay:
        return serves
    if serves.team is None:
        return Winner(ball_team, "ball", min(serves.conf, ball_conf))

    ball_decides = not _settles(rally, after) or (
        ball_conf >= rule.ball_min_conf
        and not (rule.first == "serves" and _settles_clearly(rally, after, rule.clear_gap_s))
    )
    if ball_team == serves.team:
        conf = max(serves.conf, min(ball_conf, rally.serve.conf))
    elif ball_decides:
        conf = min(serves.conf, ball_conf) * (1 - serves.conf)
    else:
        conf = serves.conf * (1 - ball_conf)
    return (
        Winner(ball_team, "ball", conf)
        if ball_decides
        else Winner(serves.team, serves.source, conf)
    )


def _servers_known(rally: Rally, after: Rally) -> bool:
    return min(rally.serve.conf, after.serve.conf) >= KNOWN_SERVER_CONF


def _settles(rally: Rally, after: Rally | None) -> bool:
    """Whether the next serve shows the winner, by the rule that gave the serves' winner."""
    return after is not None and next_serve_settles(
        rally.serve.server, after.serve.server, servers_known=_servers_known(rally, after)
    )


def _settles_clearly(rally: Rally, after: Rally | None, max_gap_s: float) -> bool:
    """Whether the next serve shows the winner and nothing the run saw puts that in doubt.

    A `conf` over RULES_CONF means that the serving team was sure. Both servers must be known, and
    the next serve must come soon after the rally."""
    return (
        after is not None
        and _settles(rally, after)
        and rally.conf > RULES_CONF
        and _servers_known(rally, after)
        and after.start_t - rally.end_t <= max_gap_s
    )
