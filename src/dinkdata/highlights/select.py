"""The rule-based reel selector: each player's best rallies of a game (DESIGN 3.3, 6.12 point 1).

Every rally scores for each of the game's four players with the rules of DESIGN 3.3:

- A long rally: the score is the rally's length over the game's median rally length, and a rally
  at least as long as the median has the `long_rally` reason. In doubles all four players take
  part in every rally.
- A rally the player's team won on that player's serve: `SERVE_WON_BONUS` and `serve_won`.
  Only when the rally's confidence is above `RULES_CONF`, so a win that only the side-out rules
  suggest, when the partner serves next, never earns it (ADR 0019, DESIGN 6.9), and only when
  the server is known (`serve.conf` at least `KNOWN_SERVER_CONF`).
- The game's final rally: `FINAL_BONUS` and `final_rally`.
- A winner the player hit: `WINNER_BONUS` and `winner`, or `ace` when the winning shot is the
  serve. Only when `select_rallies` is called with `winners=True`. `dink run` leaves it off until
  #270.

A winner in a reel is always a winner in the stats, because `judge_winner` decides. A rally it
leaves out gives no reason, such as one with an unknown hitter, or with an unknown end and an
unseen bounce. A serve the receiver touches is no winner, so it is no ace. Reels are stricter than
the stats in two ways: a winner less sure than `WINNER_CONF` gives no reason, and neither does a
rally that only the side-out rules decide.

A rally with none of these reasons isn't a candidate, and a replay never is. Each reel then keeps
the best-scoring rallies while it has fewer than `MAX_CLIPS` clips and stays within
`MAX_REEL_S` seconds of padded clips. The result is the same `RallyList` a person writes by hand,
so `build_highlights` turns it into highlights.json.
"""

import statistics
from typing import NamedTuple, get_args

from dinkdata.contracts.common import PlayerId, team_of
from dinkdata.contracts.game_log import EventLog, Rally
from dinkdata.contracts.games import KNOWN_SERVER_CONF
from dinkdata.contracts.highlights import ClipReason
from dinkdata.highlights.build import END_PAD, START_PAD, RallyList, RallyPick, clip_span
from dinkdata.serves.sequence import RULES_CONF
from dinkdata.stats.compute import judge_winner
from dinkdata.stats.shots import last_hit

PLAYERS: tuple[PlayerId, ...] = get_args(PlayerId)
SERVE_WON_BONUS = 0.5
FINAL_BONUS = 0.5
WINNER_BONUS = 1.0
"""For a winner or an ace, once. A first guess, to check by watching reels (#270)."""
WINNER_CONF = 0.5
"""A winner or an ace less sure than this gives no reason."""
MAX_CLIPS = 8
MAX_REEL_S = 90.0
"""DESIGN 3.3 asks for about 5 to 8 clips and 30 to 90 s in total."""


def select_rallies(log: EventLog, *, winners: bool = False) -> RallyList:
    """The picks for every player's reel of every game in `log`. `winners` adds the winners and
    aces each player hit."""
    flat = [r for g in log.games for r in g.rallies]
    next_start = {r.id: after.start_t for r, after in zip(flat, flat[1:], strict=False)}
    picks: list[RallyPick] = []
    for game in log.games:
        rallies = [r for r in game.rallies if not r.replay]
        if not rallies:
            continue
        median = statistics.median(r.end_t - r.start_t for r in rallies)
        final = rallies[-1].id
        winning_shots = {r.id: _winning_shot(r) for r in rallies} if winners else {}
        for player in PLAYERS:
            scored: list[tuple[float, float, RallyPick]] = []
            for rally in rallies:
                length = rally.end_t - rally.start_t
                reasons: list[ClipReason] = []
                score = length / median
                if length >= median:
                    reasons.append("long_rally")
                if (
                    rally.serve.server == player
                    and rally.winner_team == team_of(player)
                    and rally.conf > RULES_CONF
                    and rally.serve.conf >= KNOWN_SERVER_CONF
                ):
                    reasons.append("serve_won")
                    score += SERVE_WON_BONUS
                if rally.id == final:
                    reasons.append("final_rally")
                    score += FINAL_BONUS
                winning = winning_shots.get(rally.id)
                if winning is not None and winning.hitter == player:
                    reasons.append(winning.reason)
                    score += WINNER_BONUS
                if not reasons:
                    continue
                start, end = clip_span(rally, next_start.get(rally.id), START_PAD, END_PAD)
                pick = RallyPick(
                    game_id=game.id,
                    player_id=player,
                    rally_id=rally.id,
                    reasons=reasons,
                    score=score,
                )
                scored.append((rally.start_t, end - start, pick))
            kept: list[tuple[float, RallyPick]] = []
            total = 0.0
            for start_t, seconds, pick in sorted(scored, key=lambda s: -s[2].score):
                if len(kept) < MAX_CLIPS and total + seconds <= MAX_REEL_S:
                    kept.append((start_t, pick))
                    total += seconds
            picks.extend(pick for _, pick in sorted(kept, key=lambda k: k[0]))
    return RallyList(video_id=log.video_id, picks=picks)


class _WinningShot(NamedTuple):
    hitter: PlayerId
    reason: ClipReason
    """`winner` or `ace`."""


def _winning_shot(rally: Rally) -> _WinningShot | None:
    """The rally's winner or ace. None when there was none or it isn't sure enough."""
    # Only the rules decided this rally. Unlike for `serve_won`, the ball at the same confidence
    # is enough, because the ball is what shows a winner.
    if rally.winner_source == "next_serve" and rally.conf <= RULES_CONF:
        return None
    winner = judge_winner(rally)
    if winner is None or winner.left_out is not None or winner.conf < WINNER_CONF:
        return None
    (hitter,) = winner.players
    shot = last_hit(rally)
    is_serve = shot is not None and shot.shot_index == 1
    return _WinningShot(hitter, "ace" if is_serve else "winner")
