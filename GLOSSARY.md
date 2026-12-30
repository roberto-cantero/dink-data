# DinkData

DinkData turns a PickleCam recording of a doubles pickleball game into per-player stats and
highlight reels. This glossary fixes the words we use for the game, the footage and our data.
`docs/DESIGN.md` explains how the system works.

## The game

**Rally**:
Play from the serve until the ball is dead.
_Avoid_: point (a point is scored only by the serving team), exchange

**Rally for serve**:
A rally that some groups play before a game to decide which team serves first. It counts as the game's first rally (`docs/LABELLING.md`).
_Avoid_: warm-up, practice

**Game**:
One game inside a recording, from its first serve until the players stop and reset, or the recording ends. DinkData finds games from breaks in play, not from the score.
_Avoid_: match, set

**Side-out scoring**:
The scoring system in which only the serving team scores, each team has two servers per turn, and the first turn of a game has one server.
_Avoid_: traditional scoring

**Rally scoring**:
A scoring system in which either team can score on any rally. Supported, because no stat reads the score.

**Score call**:
The score as serving team score, receiving team score and server number, such as `4-3-2`. Only rally-level gold labels store it. No output shows it (ADR 0019).
_Avoid_: score line

**Server number**:
Whether the serving player is the first or second server of their team's turn, 1 or 2.

**Side-out**:
The moment the serving team loses the serve to the other team.
_Avoid_: turnover, change of serve

**Starting positions**:
The sides of the court a team's players stand on at the start of a game. They stand there again whenever that team's score is even. Players who lose track of the score and teams that stack break this, so DinkData uses it only as a tiebreak.

**Stacking**:
Partners lining up on non-standard sides, usually to keep a forehand in the middle.

**Two-bounce rule**:
The rule that the serve and the return must each bounce before being hit.

**Kitchen**:
The 7-foot zone on each side of the net where players may not volley.
_Avoid_: non-volley zone, NVZ

**Service court**:
The box diagonally opposite the server where the serve must land, beyond the kitchen line.
_Avoid_: service box

**Fault**:
A rule break that ends the rally, such as a volleyed return, a kitchen volley, the ball hitting a player or a foot fault.

**Rule deviation**:
A rally where the players broke the serving rules. The types are `wrong_server` (the other partner served), `wrong_side`, `extra_serve` (the team lost as server 1 and served again at the same call), `missed_side_out`, `early_side_out` (the team lost as server 1 and handed the serve over, skipping server 2) and `game_end_mismatch` (the players stopped at a score that doesn't end the game, or played on past one).
Recorded only in rally-level gold labels, never in outputs.
_Avoid_: error (errors are shots)

**Next-serve hint**:
Weak evidence for a rally's winner from the serve after it: the other team serving means the serving team lost, and the same player serving again means it won. The partner serving can mean either, so the ball decides. It looks at one pair of serves, so a scoring mistake by the players changes at most one rally.

**Net-cord serve**:
A serve that clips the net and lands in. It is live.
_Avoid_: let

**Volley**:
A shot hit before the ball bounces.

**Dink**:
A soft shot that lands in the opponents' kitchen.

**Lob**:
A high shot over the opponents.

**Winner**:
The last shot of a rally won by the hitter's team, which no opponent returned. A ball that hits an opponent counts.

**Ace**:
A winner whose last shot is the serve. A serve the receiver's paddle touches isn't an ace.
_Avoid_: service winner

**Net error**:
A rally-ending shot that hit the net before the floor and didn't get over, the `net` end reason. A shot that bounces on the hitter's own side first is `unreturned`, not a net error.

**Out error**:
A rally-ending shot whose first bounce was outside the court, or outside the service court for a serve. A shot that crossed the net and hit a wall, fence or ledge before the floor is one too.

**Close call**:
A bounce near enough a line that we flag it for review instead of calling it in or out.
_Avoid_: line call

## Players and teams

**Player**:
One of the four people playing the game, named p1 to p4.
_Avoid_: athlete, user (a user is whoever receives the stats)

**p1, p2, p3, p4**:
p1 is the first server in the recording and p2 is p1's partner. p3 receives the first serve and p4 is p3's partner. A gold label that got its rally for serve added later keeps its names, so p1 may not be the first server there.

**Team A, team B**:
Team A is p1 and p2. Team B is p3 and p4.
_Avoid_: home and away, side

**Partner identity**:
Knowing which of a team's two players is which, especially at the serve.

**Serve state**:
What the cameras show at a serve: the serving team, the serving player, the side they serve from and who receives.

**Unknown server**:
A serve whose server the pipeline can't name, with `serve.conf` below 0.5. The serve keeps the team's best guess, and stats and the partner-identity accuracy leave it out.

## Footage

**Recording**:
One PickleCam video of one camera session. It usually holds one game, and can hold warm-up, several games or a game cut off at 45 minutes.
_Avoid_: session (PickleCam's internal word), clip (a clip is part of a reel)

**Facility**:
A venue with PickleCam cameras.
_Avoid_: club, venue, site

**Camera**:
One fixed PickleCam camera filming one court.

**Camera setup**:
How a camera is mounted: down-the-line low (2 m or below), down-the-line high (above 2 m), or diagonal.
_Avoid_: angle, view

**Framing**:
Whether all four court corners are in frame for a camera's calibration: `all_corners` or `corners_cut`.

**Down-the-line**:
A camera behind one baseline, looking down the centre line.
_Avoid_: DTL in prose

**Game mode**:
Whether the players are in a game, warming up, drilling or idle.

**Segment**:
A stretch of a recording with one game mode.

**Court coordinates**:
Positions on the court in feet, with the origin at the far-left baseline corner as seen from the camera, x across and y toward the camera.

**Calibration**:
The fitted lens and position of one camera, which converts floor pixels to court coordinates.

**Keypoint**:
A named court point, such as `far_left_corner`, that calibration matches to a click.
_Avoid_: point 1, corner number

**Court line**:
A named painted line, such as `left_sideline`, that calibration fits clicks onto.

**Net top**:
The top of the net above a sideline or the centre line, the only clicks above the floor.

**Lens group**:
Cameras that share fitted lens parameters.
_Avoid_: camera model, unless the model is known

**Held-back error**:
A calibration's mean leave-one-out error over its keypoints, in pixels: each keypoint is refit without itself and measured. `camera.json` v1 stores it in `reprojection_error_px`.
_Avoid_: reprojection error, for the error of the full fit

**Review error**:
A calibration's mean error over its floor keypoints, in pixels, when each is refit without itself and without the line points within 3 ft of it. Over 6.0 px at 1080p flags the calibration for a person's review, and so does one keypoint whose held-back error is over 12.0 px. Both thresholds come from approved train and dev cameras only (`docs/COURT.md`).

**Visibility mask**:
The floor a camera can see, in court coordinates, up to 10 ft beyond the lines.

**Overlay mask**:
An image region to ignore, such as the PickleCam watermark or a facility logo.

**Background image**:
A picture of the empty court for a stretch of a recording.

## Events

**Event**:
A hit, a bounce or the ball going into the net, at one moment of a rally.

**Candidate**:
A moment the system proposes as a possible event, before the rally grammar accepts or rejects it.

**Rally grammar**:
The rules of what can follow what inside a rally.

**End reason**:
Why a rally ended: net, out, double bounce, unreturned, fault or unexplained. `docs/LABELLING.md` (End reasons) defines each one and where a rally ends.

**Game log**:
The structured record of a recording's games, rallies and events.
_Avoid_: event log, match log

## Outputs

**Stat**:
A number for one player or team in one game, such as serve in %.

**Shipped**:
A stat that passed its confidence checks. It appears in the report unless the report holds it back
(`docs/STATS.md`, Held back from the report).
_Avoid_: published

**Coverage**:
The share of player-games, among those where gold has a value for a stat, in which the run shipped that stat.

**Player-game**:
One player in one game, the unit a per-player stat is counted and judged on.

**Landing map**:
A top-down court showing where a player's serves, returns and out-errors bounced.
_Avoid_: heat map (the all-shots heat map is a later feature)

**Report**:
The one-page summary of a recording for its players, with a section per game.

**Reel**:
A short highlight video for one player, made of clips from one game.
_Avoid_: highlight video, montage

**Clip**:
One rally's stretch of video inside a reel.

**Clip reason**:
Why the selector picked a clip: `long_rally`, `serve_won`, `final_rally`, `winner`, `ace` or `dink_exchange`.

## Labels and evaluation

**Gold set**:
Labels a person made, or drafted by Claude and checked by a person, used only to measure accuracy, never to train. It has a full-event tier and a rally-level tier.
_Avoid_: ground truth, test data

**Gold owner**:
The person whose version of a kind of gold eval uses when a video has two labellers of that kind: Robby for full-event gold and ball clicks, Marti for rally-level gold (`docs/EVAL.md`).

**Full-event gold**:
Gold labels with every hit, bounce, hitter and rally outcome of a game.

**Rally-level gold**:
Gold labels with each rally's server, side and winner, plus the score as played and any rule deviation.

**Foot clicks**:
Gold labels that mark the 4 players on serve frames: the floor point midway between a player's feet, or the player hidden or out of frame. They measure foot error.
_Avoid_: foot labels, keypoint gold

**Named foot clicks**:
Foot clicks on frames during rallies in which the labeller also names each player p1 to p4. They measure whether the reel marker is on the right person.
_Avoid_: identity labels, marker labels

**Silver labels**:
Labels for training that a person checked. They start as model output or as a draft by Claude. They train models and help pick their settings, and no gate is measured on them.
_Avoid_: training gold

**Agreement game**:
A test game that Marti labels by hand and Robby reviews from Claude's draft. Comparing the two checks the drafts and sets the hit and bounce targets (ADR 0022).

**Settled rally**:
A rally whose winner the next serve shows: the other team serves next, or the same server serves again. When the partner serves next, or the same team serves next and either server is unknown, the serve sequence alone can't say who won. The M2 rally-winner gate covers settled rallies, and the M3 gate covers used winners in real rallies.

**Used winner**:
A rally winner the run is sure enough of: the run rally names a winning team, isn't a replay and has a `conf` above 0.5. The M3 rally-winner gate covers used winners in real rallies.
_Avoid_: usable winner, confident winner

**False rally**:
A run rally that starts inside a scored gold game and pairs with no gold serve within 3 seconds. A run rally outside every scored gold game isn't one, because it may be real play nobody labelled.
_Avoid_: extra rally (the `extra_rallies` row pairs both ends within 0.5 seconds)

**Held-out facility**:
A facility whose recordings are used only for testing.

**Baseline**:
The trivial prediction a count stat must beat: the same median count for every player-game, taken from dev gold recordings other than the one being judged. Players don't carry over between recordings, so there is no per-person median.

**Patch**:
A human correction stored on top of a pipeline run's output.
_Avoid_: edit, fix

**Run**:
One execution of the pipeline over a set of recordings.

**Prototype**:
The version of DinkData we show PickleCam's CEO: stats and reels that meet their gates on held-out facilities, built on hand-downloaded games (ADR 0018).
_Avoid_: MVP, demo. The old `legacy-prototype` tag is unrelated
