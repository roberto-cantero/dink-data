"""The rule-based reel selector: each player's best rallies of a game (DESIGN 3.3, 6.12 point 1).

Every rally scores for each of the game's four players with the M2 rules of DESIGN 3.3:

- A long rally: the score is the rally's length over the game's median rally length, and a rally
  at least as long as the median has the `long_rally` reason. In doubles all four players take
  part in every rally.
- A rally the player's team won on that player's serve: `SERVE_WON_BONUS` and `serve_won`.
  Only when the rally's confidence is above `RULES_CONF`, so a win that only the side-out rules
  suggest, when the partner serves next, never earns it (ADR 0019, DESIGN 6.9), and only when
  the server is known (`serve.conf` at least `KNOWN_SERVER_CONF`).
- The game's final rally: `FINAL_BONUS` and `final_rally`.

A rally with none of these reasons isn't a candidate, and a replay never is. Each reel then keeps
the best-scoring rallies while it has fewer than `MAX_CLIPS` clips and stays within
`MAX_REEL_S` seconds of padded clips. The result is the same `RallyList` a person writes by hand,
so `build_highlights` turns it into highlights.json. Winners and aces come in M3.
"""

import statistics
from typing import get_args

from dinkdata.contracts.common import PlayerId, team_of
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.games import KNOWN_SERVER_CONF
from dinkdata.contracts.highlights import ClipReason
from dinkdata.highlights.build import END_PAD, START_PAD, RallyList, RallyPick, clip_span
from dinkdata.serves.sequence import RULES_CONF

PLAYERS: tuple[PlayerId, ...] = get_args(PlayerId)
SERVE_WON_BONUS = 0.5
FINAL_BONUS = 0.5
MAX_CLIPS = 8
MAX_REEL_S = 90.0
"""DESIGN 3.3 asks for about 5 to 8 clips and 30 to 90 s in total."""


def select_rallies(log: EventLog) -> RallyList:
    """The picks for every player's reel of every game in `log`."""
    flat = [r for g in log.games for r in g.rallies]
    next_start = {r.id: after.start_t for r, after in zip(flat, flat[1:], strict=False)}
    picks: list[RallyPick] = []
    for game in log.games:
        rallies = [r for r in game.rallies if not r.replay]
        if not rallies:
            continue
        median = statistics.median(r.end_t - r.start_t for r in rallies)
        final = rallies[-1].id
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
