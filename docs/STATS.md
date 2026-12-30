# Stat definitions

This file is the authority for stat code in `src/dinkdata/stats/`. A stat's code must match its
definition here, and each rule has a unit test built from a hand-written game log. Changing a
definition means updating this file, its tests and its code in one PR that both owners approve.
`docs/DESIGN.md` section 3 explains why these stats were chosen.

## Rules for every stat

- A stat is a pure function of `events.json`. It reads no video and runs no model. One shipping
  rule also takes the camera's framing and each team's half (Serve stats by framing and end).
- Every stat returns a value, a numerator and denominator where they apply, a confidence, a
  shipped flag and, when not shipped, a reason.
- A stat ships only if its confidence passes its threshold and the events it needs were
  visible. Otherwise it is left out with a reason such as `near_court_not_visible`.
- Counts are per player per game.
- No stat reports the score or a number players could check against it: no final score,
  games won, points scored or rallies won (ADR 0019). Many players lose track of side-out
  scoring, so a correct count would still look wrong to them.
- Values marked provisional are confirmed on real labelled games before they are frozen.

## v1 stats

| Stat | Who | Definition |
|---|---|---|
| Serve in % | Player | Serves whose first bounce lands in the diagonal service court, divided by serves |
| Serve depth | Player | Feet from the serve's first bounce to the receiver's baseline, bucketed as deep (5 ft or less), medium (over 5 to 10 ft) or short (over 10 ft). Provisional |
| Return in % | Player | Returns whose first bounce lands in the serving team's half, divided by returns |
| Return depth | Player | Feet from the return's first bounce to the serving team's baseline, with the same buckets |
| Net errors | Player | Rally-ending shots by the player that hit the net before the floor and didn't get over, the `net` end reason. A shot that bounces on the player's own side first is `unreturned`, not a net error |
| Out errors | Player | Rally-ending shots by the player whose first bounce was outside the court, or that crossed the net and hit a wall, fence or ledge before the floor |
| Serve faults | Player | Serves that ended the rally `net`, `out` or `unreturned`, including a serve that bounces on the server's own side. Counted separately from net and out errors |
| Winners | Player | The last shot of a rally the player's team won, which no opponent returned. A ball that hits an opponent counts |
| Landing map | Player | The court positions of the player's serve bounces, return bounces and out-error bounces |

## Edge cases

- A serve that touches the kitchen line is a fault. A serve on any other line of its service
  court is in.
- A return or third shot hit before it bounced is a fault, under the two-bounce rule.
- A serve whose first bounce the camera can't see is left out of serve in % and depth. It
  is not counted as in or out, unless it ended the rally `net`, `out` or `unreturned`.
- A net-cord serve that lands in is in.
- A close call is flagged for review and left out until reviewed. This covers the landing
  map's out errors too: an out error on an unreviewed close call isn't marked.
- An error belongs only to the shot that ended the rally.
- A rally where the players broke the serving rules still counts. Its winner comes from what
  happened on court, never from the score.
- A replayed rally doesn't count toward any stat.
- A rally with no hits in the game log is left out of net errors, out errors, serve faults and
  winners for all 4 players.
- A rally with hits whose end is `null` or `unexplained` is left out of net errors, out errors
  and serve faults for all 4 players. It can still have a winner.
- Those two rules never depend on who won the rally. Leaving a rally out for one team only would
  show which team won it (ADR 0019).

## How the code reads these rules

`src/dinkdata/stats/compute.py` follows these readings, and each has a unit test. Court
positions and zones follow `docs/COURT.md`, and `src/dinkdata/court/zones.py` holds the zones.

### Shots and bounces

- A shot's first bounce is the first bounce after it and before the next hit. Net events in
  between are skipped, so a net-cord serve is judged by where it lands.
- The code judges in or out from the bounce's `court_xy`, not from the bounce's `in` field.
- A serve's bounce is taken to be on the receivers' half. It is in if it lands in the service
  court diagonal from the server's side.
- A return is in if it lands in the court on the servers' half. That half is the one the
  serve didn't land on. When the serve's bounce wasn't seen, the return only has to land in
  the court.
- A serve or return that is the rally's last shot in a rally that ended `net` counts as not in. In
  a rally that ended `out` or `unreturned` it counts as not in when its first bounce has no
  `court_xy`, because it hit a wall first or landed out of view. A shot with no bounce marked
  counts the same way. Robby decided the wall case on 28 December 2026.
- A return hit before the serve bounced counts as not in. The serve isn't judged.
- When the third shot is hit before the return bounced, the return isn't judged.

### Depth, errors and winners

- Depth counts only the serves and returns that landed in. It measures the distance to the
  baseline of the half where the ball landed.
- Net errors, out errors and serve faults come from the rally's `end_reason` and its last hit.
  A rally that ended `net`, `out` or `unreturned` on the serve is a serve fault. It is not a
  net or out error.
- A net error needs the `net` end reason: the shot hit the net before the floor and didn't get
  over. A shot that bounces on the hitter's own side first ends the rally `unreturned` at that
  bounce, even if the ball then touches the net (docs/LABELLING.md, End reasons). It is not a
  net error. Robby decided this on 15 December 2026.
- A serve that bounces on the server's own side is labelled `unreturned`, and it counts as a
  serve fault. A serve fault from `unreturned` has no landing point. Robby decided this on 15
  December 2026. An `unreturned` rally shot after the serve is no error.
- A shot is a winner when the hitter's team won the rally, the shot was the rally's last hit,
  and one of these holds:
  - The rally ended `double_bounce`.
  - The rally ended `fault`. No opponent hit came after the shot, so the fault is the ball
    hitting an opponent. The game log can't tell this from an opponent touching the net,
    which also counts.
  - The end is `null` or `unexplained`, and the shot's first bounce was seen in the court on
    the opponents' half. That is a hard shot whose second bounce left the picture.
- A rally that ended `unreturned` has no winner, because an opponent's paddle touched the
  ball.
- The landing map shows the seen first bounces of the player's serves and returns, and the
  bounces of their out errors. Serve faults appear with the serves. An out error on an
  unreviewed close call is left off the map, as it is left out of the out error count.

### Confidence and shipping

A stat collects items. A counted item adds to the stat. Its confidence is the lowest of the
`conf` of each event it used and one more, which depends on the item:

| Item | Also uses | Because |
|---|---|---|
| Serve: serve in %, serve depth, landing map | `serve.conf` | It needs the right server |
| Return: return in %, return depth, landing map | The higher of `serve.conf` and the rally's `conf` | It needs the serving team, not which partner served. Both are at most as sure as the team is |
| Net error, out error, serve fault, winner, and an out error on the landing map | The rally's `conf` | It needs how the rally ended or who won |

The rally's `conf` drops when the ball and the serves name different winners (`docs/DESIGN.md` 6.9).
That says nothing about where the serve or the return landed, so it lowers only the last row, and
the return of a rally whose server is unknown. Net errors, out errors and serve faults don't read
the winner, but the ball's winner comes from the same end reason and last shot as they do. For the
same reason, a serve or return that only the end reason calls not in, such as one into the net, also
takes the rally's `conf`.

A left-out item might belong to the stat but couldn't be judged, and it has a reason. When the
hitter is unknown, the item is left out for every player who might have hit it. A serve whose
`serve.conf` is below 0.5 has an unknown server, so its serve in %, serve depth, serve fault,
winner and landing map items are left out for both players of the serving team, and it earns no
`serve_won` clip (#189).

A stat's confidence is the mean confidence of its counted items times the share of its evidence
that was counted. For a percentage, a depth or the landing map, that is the share of its items.
For net errors, out errors, serve faults and winners, it is the share of the game's rallies that
weren't left out of that count for the player. Every judged rally is evidence for a count, even
when the error or winner wasn't the player's. A count of 0, or a stat with no items at all,
starts from the mean `conf` of the game's rallies instead.

The stat ships if its confidence is at least 0.5 (provisional) and it has something to show. A
percentage needs a denominator, a depth needs a serve or return that landed in, and a landing
map needs a point.

A count ships for no player in a game where more than 15% of the rallies were left out of that
count (provisional). A rally counts toward the limit when it is left out of that count for any
player. So a rally with an unknown winner uses up the limit of winners only, and an out error on
a close call that of out errors only. Each count's limit is the same for all 4 players, so it
doesn't show who won. Past it, all 4 players get the same reason, the most common one among the
rallies left out of that count.
The 15% stands until real games set it. In made-up games at the limit, net and out errors meet
the 90% target at up to 50 rallies and miss it at 60, with about 85% off by at most 1.

### Serve stats by framing and end

A serve stat is only right when the pipeline tells the server from their partner. How often it
does depends on the camera's framing, whether all four court corners are in frame, and on the end
the serving team stands at, near the camera or far from it. The target is 95% of named servers
right (`docs/DESIGN.md` 6.6 step 6). The M2 test read (#224) set which pairs ship:

| Framing | Near team | Far team |
|---|---|---|
| All four corners in frame | Left out, 92.7% of 165 | Left out, 90.6% of 202 |
| Corners cut | Left out, 92.3% of 195 | Ships, 99.0% of 313 |

The table is `SERVE_STATS_SHIP` in `src/dinkdata/stats/serve_ends.py`. Until a pair passes on
test, it stays left out, whatever dev says. On a camera with all four corners in frame, no player
gets serve stats. A team that changes ends during a game, or whose end no rally shows, gets none on
any camera. Robby decided on 22 December 2026 to leave out only the team at the failing end (#203,
decision 3).

- A team that plays from an end that doesn't ship gets no serve in %, serve depth or serve
  faults in that game, for both partners. Its landing map leaves out its serves and is judged on
  its returns and out errors alone. The other team keeps its serve stats.
- When the teams change ends during a game, both teams play from both ends, so both ends must
  ship. One rally at a failing end leaves out a team's serve stats for the whole game.
- A team's end is the half its players' feet show during a rally. It is read from every rally of
  the game, not only those the team serves, because which rallies a team serves depends on which
  it won. A rally where the feet don't show the halves is skipped. When no rally shows them, both
  ends must ship.
- Return stats, net errors, out errors, winners and `serve_won` clips don't change.
- The reason is `low_attribution_conf`, as for an unknown server, even when the team never served.
  The landing map has it too when it has no returns or out errors to show.
- The rule never looks at who served or won (ADR 0019). A serve fault left out only by this rule
  doesn't count toward the 15% limit, so it can't stop the other team's count. One with an unknown
  server still counts, as before.
- The serves taken off the landing map don't lower its confidence. If they did, the map would
  ship only for a team that served little. Only the serving team scores, so that would show who
  lost.

### Reasons

A stat that doesn't ship has one of these reasons.

| Reason | Meaning |
|---|---|
| `no_rallies` | The game has no rallies apart from replays |
| `no_serves`, `no_returns` | The player hit no serve or return that could be judged |
| `no_serves_in`, `no_returns_in` | No serve or return landed in, so there is no depth |
| `no_bounces` | The landing map has no points |
| `bounces_not_visible` | The camera didn't see the bounces the stat needs |
| `close_call_review` | A close call waits for a person's review |
| `low_attribution_conf` | The hitter is unknown, or the team plays from an end where partners aren't told apart well enough |
| `winner_unknown` | The rally's winner is unknown |
| `events_missing` | The rally has no hits in the game log |
| `end_unknown` | The rally has hits, but how it ended is `null` or `unexplained` |
| `low_conf` | The confidence is below the threshold, and no item was left out |

When items were left out, the reason is the most common left-out reason. Past the 15% limit, a
count's reason is the most common one among the game's rallies left out of that count.

## Shipping rules

- For each stat, each player's count must be off by at most 1 in at least 90% of test
  player-games where it's shipped, and better than the median-count baseline.
- For a percentage, both the numerator and the denominator must be off by at most 1. For a
  depth stat, each bucket must be. The landing map has no count, so bounce position error
  judges it.
- The median-count baseline is one median per count stat over the dev gold player-games
  (`docs/EVAL.md`). A stat beats it when its off-by-1 share is higher, or the shares tie and
  its mean error is lower.
- Coverage is reported overall and per camera setup. The provisional overall floor is 70% of
  player-games. Each camera setup gets its own floor after M1.

### Held back from the report

The report hides these stats for all 4 players of every game, even when they ship, because none has
met the shipping rules above on test yet. That is every stat on the page. They show "Not measured"
and "We can't measure this accurately enough yet."

| Stat | On 3 dev games (#315) |
|---|---|
| Serve in %, serve depth, net errors and out errors | Never shipped, so nobody knows how accurate they are |
| Return in % | 0 of 6 player-games within 1 of gold, mean error 4.33 |
| Return depth | 1 of 6 player-games within 1 of gold, mean error 2.17 |
| Winners | 7 of 8 player-games within 1 of gold (87.5%), no better than the median-count baseline |

The landing map follows them. It draws the serves when both serve stats show, the returns when both
return stats show, and the out errors when their count shows. While all three are hidden, the map
shows the same message for everyone.

- `stats.json` keeps the values, so `dink eval` still measures them.
- The list is `NOT_ACCURATE_YET` in `src/dinkdata/report/build.py`. A stat comes off it in a PR
  whose `dink eval` table shows that it meets those rules on test. Winners, net errors and
  out errors must also beat the baseline.

## Later stats

In this order unless the beta says otherwise: dink success rate (a dink that lands in the
opponents' kitchen and isn't an error), an all-shots heat map, unforced errors and forehand
versus backhand. Both owners approve any other stat first.
