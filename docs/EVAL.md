# Evaluation

How we measure accuracy and cost. Code in `src/dinkdata/eval/` follows this file.
`docs/DESIGN.md` section 10 has the reasoning, and ADR 0013 records the decision.

## The command

`dink eval --run <run_id> --split dev` or `--split test` compares a pipeline run with the gold
labels. It prints a markdown table for the PR, broken down by camera setup, and appends the
results to `eval/{run_id}.csv`. A small synthetic version runs in CI.

- Eval reads and writes `data/r2/` by default, a local folder laid out like the bucket. Its CSV
  then stays on that machine. With `--r2` it reads the bucket and appends to the shared history
  in R2. `docs/DATA.md` has the commands that fill `data/r2/`.
- Each video's split comes from the catalog. `--split train` is refused, and a video or a
  ball-label row from another split is skipped and listed.
- Eval uses each video's latest gold version. When a video has two labellers of one kind, as
  the agreement game does, eval uses that kind's gold owner. The owner is the person who
  reviews that kind of gold (ADR 0022):

  | Kind | Gold owner |
  |---|---|
  | `gold-events` | robby |
  | `gold-rallies` | marti |
  | `ball` | robby |
  | `feet`, `named_feet` | none |

  When the owner has no file for the video, or the kind has no owner, eval takes the first
  handle in alphabetical order. The notes say which labeller it used and why.
  `--gold-labeller <kind>=<handle>`, such as `--gold-labeller gold-events=marti`, picks one
  kind's labeller and can be repeated. A bare `--gold-labeller <handle>` picks every kind, and
  a per-kind value wins over it. A video without that labeller's file has no gold of that kind,
  and a note says so.
- The table lists the label versions it used. When it scores test, it also lists the dev gold
  behind the baseline, as `baseline-gold-events`. Event gold with no finished game is listed as
  `unfinished-gold-events` (see Unfinished gold).
- A stage with no run file on any video of the split has the status `not run`. If only some
  videos have the file, the gold videos without it count as all missed (see Matching). A file
  that is present but invalid stops the command. A metric whose inputs don't exist yet, such as
  GPU time in a run with no `run.json`, foot error before anyone has clicked feet on the split,
  or the marker check before anyone has named feet on it, has the status `not measured` and a
  reason.
- `dink eval --run <new> --against <old>` compares two runs from their CSV rows. It prints each
  metric's change and the verdict per camera setup (see Comparing two runs). The flag is
  `--against`, not `--baseline`, because baseline already means the median-count prediction.
- `dink eval agreement <video_id> --labellers <a> <b>` scores b's full-event gold as if it
  were a run, against a's. It scores only the games both finished, and maps both labellers'
  bounces with the camera's latest calibration. It writes `eval/agreement/{video_id}.csv`, and
  the events gate reads its F1 from the agreement game only. The target comes from the blind
  run, Marti v6 against Robby v1: hit F1 0.986 and bounce F1 0.954, so the gate needs 0.956 for
  hits and 0.924 for bounces. The command reads each labeller's latest version, so a run today
  scores the reconciled files, not the blind run. The agreement game is the test
  game `v_642722c65f9a99e5`, where Marti's hand labels are scored against Robby's reviewed
  Claude draft, so the same comparison also checks the drafts (ADR 0022). If hit or bounce F1
  there is below 0.95, both owners go through every difference before the gate uses it. What
  they learn may change the labelling rules and the gold, but never tunes a model or threshold.
  When both labellers clicked feet on the video, it adds `foot_click_agreement_ft` (see Foot
  rows), and then it needs no full-event gold.

## Matching

- Gold covers the games someone labelled, which may be only part of a recording. Every row
  that uses rally-level or full-event gold scores only what falls inside a gold game's time
  span, except a run event that matches a gold event from just outside it. Other run rallies,
  events and clips outside every gold game are left out, and their count is a separate row. A
  clip inside a gold game whose rally has no gold match counts as a fail.
- A dev or test video that has gold but no run file for a stage counts as all missed for that
  stage, and the notes list it. Its gold events, rallies and ball positions are false negatives
  or missed rallies, and its stats count as not shipped. Rows over matched items or shipped
  stats, such as hitter accuracy, precision and off by at most 1, leave the video out. Without
  this rule, skipping hard videos would raise recall and coverage. Unfinished event gold doesn't
  count as gold here (see Unfinished gold).
- Hits, bounces and net events match one to one, per type, within 2 frames, by frame index.
  Matching comes before the gold game limit: a run event that matches a gold event counts even
  if it falls just outside the gold game, as a first serve found 1 frame early does. Only
  unmatched run events outside every gold game are left out.
- Gold bounces include the wall, fence or ledge touch that ends a rally, whether the ball landed
  in first or not. Labellers mark it with X (docs/LABELLING.md). The bounce rows count it like
  any bounce.
- Rallies pair with gold in two ways, both one to one and by time. The rally rows pair a rally
  when its start and its end are both within 0.5 seconds. The rows that judge a rally's server
  or winner pair it when its serve is within 3 seconds, whatever its end is (see Rally pairing).
  Both use rally-level gold, and finished full-event gold where a game has it (see Rally rows).
  Games match by the largest overlap in time. Players match by id after the recording's one team
  choice (see Team names), so a partner swap counts as an error.
- A ball position more than 10 px from the click counts as a false positive and a false
  negative. "Ball rows" below says which frames count toward the gate.
- Gold bounces store pixels. Eval maps them to feet with the calibration the run's
  `events.json` names. If the run names none, it uses the latest calibration of the video's
  camera. That one can be newer than the video, so the feet are wrong if the camera moved in
  between. Only the gold stats and the winner and ace clip rows use those feet. The bounce rows
  leave such a video out, because the run couldn't place a bounce either, and the notes list it.
- A bounce's `in` says whether the shot was in, not whether the ball landed inside the lines. A
  serve must land in the diagonal service court, a return in the servers' half and a later shot
  in the opponents' half. When the half or the hitter isn't known, landing in the court is
  enough. A serve, return or later shot that ended the rally in the net isn't in, and neither is
  a return hit before the serve bounced. A bounce that isn't a shot's first is judged by the
  court lines. Eval works out gold's `in` this way, and the run must use the same meaning.
- A run bounce whose `in` is null counts as a wrong call when gold has one, so leaving out hard
  bounces can't raise in/out accuracy. A bounce where gold's `in` is null is left out.

## Rally pairing

Gold serve times are often about 0.5 seconds late, so pairing on both ends within 0.5 seconds
judged about 1 in 10 settled rallies on dev. Both owners agreed on #224 to pair by serve time for
the rows that judge a server or a winner, and to leave the gold and the gate targets as they are.

| Rows | Pairing |
|---|---|
| Rally rows: `start_and_end_within_0_5s`, `missed_rallies`, `extra_rallies`, `outside_gold_games` | Start and end both within 0.5 seconds |
| `server_accuracy`, `side_accuracy`, `team_accuracy`, `swapped_recordings` | Serve within 3 seconds |
| Partner identity and unknown server rows, with their framing rows | Serve within 3 seconds |
| Rally-winner rows. `settled_share` counts gold rallies only and needs no pairing | Serve within 3 seconds |
| The recording's one team choice. Hitter accuracy and the stat, baseline and coverage rows use the choice but pair no rallies | Serve within 3 seconds |
| End-reason rows, on finished full-event gold only | Serve within 3 seconds |
| Serve-detection rows | Serve within 3 seconds, and again within 0.5 seconds |
| Highlights rows, with the winner and ace clip rows | A clip's run rally goes to a gold game as in the rally rows, then to the gold rally it overlaps. The winner and ace clip rows pair player ids by the serves within 3 seconds |
| Game-boundary rows | None. Games pair by overlap |

- Both pairings cover the whole video before the gold game limit. Each rally pairs at most once,
  and among the possible pairings eval keeps the most pairs, then the smallest total gap. An extra
  serve near a real one stays unpaired when the real one is nearer to gold, unless using it lets
  another gold serve pair.
- In the serve-state, partner identity and rally-winner sections, a matched rally is one paired by
  its serve.
- `dink eval agreement` pairs two labellers' rallies the same way for its rally and rally-winner
  rows. The events gate doesn't read them.
- Evals saved before #254 paired the server and winner rows on both ends within 0.5 seconds. Score
  a run again before comparing those rows with a newer eval, because `--against` can't tell.

## Team names

p1 is the recording's first server, so a run that misses that serve can call gold's team A its team
B for the whole recording. Players find themselves by photo (DESIGN 3.1), so no output
depends on which team is called A. Eval scores whether the players are the same people, not whether
the two teams have the same names.

- Each recording takes one of two namings of the run's teams: as named, or with A and B swapped. A
  swap trades p1 with p3, p2 with p4 and winner A with winner B. It never swaps partners.
- Eval takes the naming whose serving team agrees with gold on more of the recording's matched
  rallies, paired by serve. A tie, or a recording with no matched rally, stays as named.
- The choice reads only the serving team. It never reads rally winners, because the rally-winner
  gate reads rows that use the choice.
- There is one choice per recording, never one per game. A run whose team names flip partway
  through is still wrong on one side of the flip.
- The server and team rows, the rally-winner rows, hitter accuracy, and the stat, baseline and
  coverage rows read the run through this choice. The partner identity and marker rows pair people
  per game instead.
- A swapped recording can also have a team's partners the other way round, because p3 is whoever
  received the first serve the run found. Its team and winner rows are then right, and its server,
  hitter and stat rows are still wrong for that team.
- `serve_states / swapped_recordings` counts the recordings where eval took the swap, with `n` the
  recordings that have a matched rally. It is information, and its interval resamples recordings.
  The better of two namings flatters a recording with few matched serves, so the notes give the
  serve counts behind each swap.
- `dink eval agreement` compares names as labelled. Both labellers follow the same naming rule, so
  a team swap between them is a labelling mistake.

## Unfinished gold

The studio can save event gold before every rally is labelled. Eval would read a rally nobody has
labelled as one with no events, so it leaves the whole game out until its labels are finished.

- A gold game is finished when it has rallies, and each one is reviewed, has an end reason and has
  at least one hit. A labeller who can't tell how a rally ended picks `unexplained`. Start, end and
  winner can be confirmed without marking any events, so the `reviewed` flag alone isn't enough.
- The event, end-reason, attribution, bounce, stat and coverage rows and the baseline leave an
  unfinished game out. Run events inside it are dropped. They are neither false positives nor
  counted as outside every gold game. Matching still comes first, so a run event that matches a
  finished game's gold event counts even if it falls just inside an unfinished game.
- The rally, serve-state and rally-winner rows use the game's rally gold instead. Rally gold and
  ball labels have no `reviewed` flag, so this rule doesn't apply to them.
- The notes list each unfinished game by its video id and game id. If no finished game is left, the
  rows are `not measured` and say so.
- A video with no finished game is listed as `unfinished-gold-events`, or as
  `baseline-unfinished-gold-events` for dev gold when scoring test. `--against` doesn't count it as
  a game.

## Metrics

| Stage | Metric |
|---|---|
| Calibration | Held-back error: mean leave-one-out pixel error over the keypoints. Review error: the same with each keypoint's line points within 3 ft also left out, and the share of calibrations flagged for review, over 6.0 px or with one keypoint's held-back error over 12.0 px, thresholds set from train and dev cameras only, from `clicks.json` (`docs/COURT.md`) |
| Ball | Precision, recall and F1 within 10 px at 1080p, also at 5 and 20 px, and the median error |
| Players | Partner identity at the serve over serves within 3 seconds of gold with a named server, and the share of unknown serves, for the near and far team separately and per framing. Foot error in feet on foot clicks, overall and for the near and far half, the share of clicked feet the run missed, the share of players out of frame, and the share of the run's feet estimated from the hips. Hitter identity is the Attribution row |
| Serve states | Server, side and team accuracy over rallies whose serve is within 3 seconds of gold, and the number of recordings whose team names eval swapped. The share of gold serves the run found within 3 seconds and within 0.5 seconds, and the share of detected serves inside scored gold games that pair with a gold serve within 3 seconds. The M3 rally goal reads the two shares at 3 seconds |
| Rallies | Start and end within 0.5 seconds, and missed or extra rallies |
| Hits, bounces, net | Precision, recall and F1 within 2 frames, about 67 ms |
| End reasons | The share of rallies where the run gives an end reason, and the share of the given ones that match gold, over rallies whose serve is within 3 seconds of gold. Rallies that gold calls `unexplained` are left out |
| Attribution | Hitter accuracy among matched hits |
| Bounces | Position error in feet, in/out accuracy and close-call rate |
| Rally winners | The share of rallies whose winning team matches gold, over rallies whose serve is within 3 seconds of gold, reported separately for settled rallies (the other team or the same server serves next), rallies the serves can't settle (the partner serves next) and each game's last rally, which has no next serve. Replays are left out. Also reported for games with and without rule deviations in the gold labels, and the share of gold rallies that are settled. For M3, the share of used winners that are right, in real rallies and with false rallies counted as wrong, and the share of real rallies with a used winner |
| Games | The share of gold games whose first serve and last rally the run found within 3 seconds, and missed or extra games |
| Stats | For each stat, the share of player-games off by at most 1 and the mean error, next to the same numbers for the median-count baseline. Only player-games where the run shipped the stat and gold has a value count |
| Highlights | The share of clips containing the whole rally, and the share of player-frames with the marker on the right player, from named foot clicks. For winner and ace clips, on full-event gold: the share that are right, the share of gold winners and aces found, and the share containing the whole rally |
| Coverage | Among player-games where gold has a value, the share where the run shipped the stat, overall and per camera setup |
| GPU time | Mean GPU-seconds per video, in total and for each stage, from the stages `run.json` says finished on CUDA. CPU and MPS seconds are a separate row. Information only. The cost-per-video target waits for M4 |

## Ball rows

- Ball labels cover short clips, so only labelled frames count. A prediction on any other frame
  is neither right nor wrong.
- The gate rows use clicked balls and every hidden frame, where a visible prediction is a false
  positive. CVAT marks only the first hidden frame of a gap as clicked, but the labeller judged
  the whole gap. The `filled_` rows use the visible frames CVAT filled between clicks.
- Each radius scales with the video's height. The height comes from the calibration the run
  names, or else the latest calibration of the video's camera. A video with `ball.parquet` but
  neither calibration is left out, and the notes list it.
- A video with ball labels but no `ball.parquet` counts as all missed, and the notes list it.
  With no `ball.parquet` on any video of the split, the rows say `not run`.
- The median error at each radius is over the frames matched within it.
- Ball labels have no game, so the intervals resample whole videos.

## Rally rows

- A gold game is scored from finished full-event gold when the video has it for that game,
  because its rallies have exact frames. A rally gold game that overlaps a finished full-event
  gold game gives way to it. Every other rally gold game is scored from rally gold.
- An unfinished full-event gold game gives way to the rally gold of its time (see Unfinished
  gold). Without rally gold it is left out, and run rallies inside it count nowhere, as run
  events don't. The notes say which of the two happened.
- Run rallies come from the run's `events.json`. They pair on both ends within 0.5 seconds (see
  Rally pairing).
- `start_and_end_within_0_5s` is the share of gold rallies that have a paired run rally.
  `missed_rallies` counts the gold rallies without one. `extra_rallies` counts the unpaired run
  rallies inside a scored gold game, and leaves out a game where the run found no rally. Both
  are counts, so compare them only between evals on the same gold.
- `outside_gold_games` counts the unpaired run rallies outside every scored gold game. A run
  rally in the part of a rally gold game that a full-event gold game replaced but didn't cover
  counts here too. It is information, and its interval resamples videos.
- A video with rally or event gold but no `events.json` counts as all missed. The serve-state
  rows over matched rallies leave it out (see Serve-detection rows for the others).
- `server_accuracy`, `side_accuracy` and `team_accuracy` are over the rallies paired by serve
  within 3 seconds, replays included. Side is the side of the court the server stood on. Server
  and team are judged after the recording's one team choice (see Team names), so a run that
  swaps two partners gets their serves wrong in server accuracy and right in team accuracy.

## Serve-detection rows

- These three `serve_states` rows say how many real serves a run finds, and how many of its serves
  are real. The rally rows can't, because a rally whose serve is right but whose end is late still
  counts there as missed. No M2 gate reads them. The M3 rally goal reads the two rows at 3 seconds
  (see M3 rally and winner goals), so they are better when higher. `serves_found_within_0_5s` is
  information.
- A detected serve is the start of a run rally in the run's `events.json`. Gold serves are the
  starts of the gold rallies the rally rows use, replays included.
- Serves pair by start time only (see Rally pairing).
- `serves_found_within_3s` is the share of gold serves with a detected serve within 3 seconds.
- `serves_correct_within_3s` is the share of detected serves that pair with a gold serve within 3
  seconds. It counts the paired serves and the unpaired ones inside a scored gold game, and `n` is
  their number.
- `serves_found_within_0_5s` is the first row at 0.5 seconds. Eval pairs the serves again at 0.5
  seconds instead of filtering the 3-second pairs.
- An unpaired detected serve is inside a gold game by its start time, not by the middle of its
  rally as in the rally rows. Otherwise a wrong rally end could change a serve row.
- Unpaired detected serves outside every scored gold game are left out, because they may be real
  play nobody labelled. No row counts them.
- The two found rows count a video with rally or event gold but no `events.json` as all missed. The
  correct row leaves it out because it has no detected serves, and leaves out a game where the run
  has none for the same reason.

## Rally-winner rows

- The rows use the rallies paired by serve (see Rally pairing). Only gold rallies of a scored gold
  game count. A video with no `events.json` is left out, except in the two rows that count every
  gold rally, `used_share` and `settled_share`.
- A rally is judged when gold names its winning team. A replay has no winner, so it is left out,
  and so is a rally whose gold winner is unknown. A run rally with no winning team, or one the
  run calls a replay, is wrong.
- `accuracy` is the share of judged rallies whose run winner matches gold, after the recording's
  one team choice (see Team names). It leaves out the rallies the run missed. It is information
  beside the M3 winner gate, which reads used winners (see M3 rally and winner goals).
- The three used-winner rows are for the M3 winner goals. M3 rally and winner goals defines a used
  winner and a false rally.
  - `used_accuracy` is the share of used winners that match gold, in judged rallies. `n` is those
    used winners. The M3 rally-winner gate reads it.
  - `used_share` is the share of real rallies with a used winner. `n` is every gold rally with a
    known winner, missed ones included, so a gold video with no `events.json` counts as all missed.
    Its 70% is a target, not a gate.
  - `used_accuracy_with_false_rallies` is `used_accuracy` with the used winners in false rallies
    counted as wrong. `n` is the first row's `n` plus those winners. It is information.
- The next gold rally in the same game decides the group, whether or not the run matched it.
  `settled_accuracy` covers rallies where the other team or the same server serves next.
  `unsettled_accuracy` covers rallies where the partner serves next, which the serves alone
  can't settle. `last_rally_accuracy` covers each game's last rally, which has no next serve. A
  replay's serve counts as the next serve of the rally before it. The M2 rally-winner gate reads
  `settled_accuracy`. Gold always names the server, so a rally the run left unsettled because
  its server is unknown still counts here when gold settles it.
- `settled_share` is the share of gold rallies with a known winner that are settled, matched or
  not, with `n` those gold rallies. It says how much of the game the M2 gate covers. It is
  information, with no better direction.
- `games_with_deviations_accuracy` and `games_without_deviations_accuracy` split the judged
  rallies by whether their game has a rule deviation in rally gold. Only rally gold records rule
  deviations, so a full-event gold game takes them from the rally gold games it overlaps, and a
  game without rally gold is in neither row. This is the only use of rule deviations.
- The other rows are shares of judged rallies, with `n` the rallies judged. No row counts
  rallies won, points, games won or rule deviations (ADR 0019).

## End-reason rows

- These two `events` rows show how often the run gives an end reason, and how often it is right.
  The ball's winner follows from the end reason and the last hitter's team, so a wrong end reason
  can give a wrong winner. They have no gate.
- They use the rallies paired by serve (see Rally pairing), replays included, in games with finished
  full-event gold. Rally gold has no end reasons.
- A gold end reason of `unexplained` means the video doesn't show why the rally ended. Nobody can
  then say whether the run is right, so both rows leave the rally out, whatever the run says. The
  notes say how many rallies that is.
- A run end reason of `unexplained` counts as none, the same as `null`, as in the stats.
- `end_reason_given` is the share of the other paired rallies where the run gives an end reason. `n`
  is those rallies.
- `end_reason_accuracy` is the share of the given end reasons that are the same as gold's. `n` is the
  rallies with a given one. Read both rows together, because a run can raise its accuracy by giving
  fewer end reasons.
- A rally the run missed is in neither row, and so is every rally of a video with no `events.json`.
  `serves_found_within_3s` shows how many serves the run found.
- `dink eval` never reads silver. To pick decoder settings on the silver games,
  `count_silver_end_reasons` and `end_reason_table` in `src/dinkdata/events/compare.py` give the
  same two shares, by camera setup.

## Game-boundary rows

- Gold games are the scored gold games of the rally rows. Run games come from the run's
  `events.json`. They pair one to one by the largest time overlap, as in `match_games`.
- `boundaries_right` is the share of gold games whose run game starts with a serve within 3
  seconds of gold's first serve and ends with a rally whose serve is within 3 seconds of gold's
  last serve. The rows read serve times only, because a run rally often ends late (K8) and so
  rarely pairs with gold within 0.5 seconds.
- `missed_games` counts the gold games without a run game.
- `extra_games` counts the unpaired run games, only on fully covered recordings. Gold often
  covers only some games of a recording, and a run game in the uncovered part may be a real game
  nobody labelled. A recording is fully covered when gold leaves at most 3 minutes uncovered at
  its start, at its end and between gold games, with the length from the catalog. On it, every
  unpaired run game is extra and counts in the gold game it overlaps most, or else the nearest.
  The notes list the recordings left out.
- Both counts have `n` the gold games they cover, so compare them only between evals on the same
  gold. Game mode (#190) is judged by extra games not going up and no serve inside a gold game
  being dropped, because the fully covered dev recordings have no extra games to remove yet.
- A video with rally or event gold but no `events.json` misses every gold game.
- No row counts games won (ADR 0019).

## Stat rows

Gold stats come from the pipeline's stat code, run on the gold `events.json` with its bounces in
feet. The run's stats come from its `stats.json`, whose games get their times from
`events.json`. A `stats.json` without an `events.json`, or for other games, stops the command.

- Gold's p1 is compared with the run's p1, or with its p3 when eval swapped the recording's team
  names (see Team names). The accuracy, baseline and coverage rows all use that pairing.
- A player-game's error is the largest difference among the numbers "off by at most 1" compares
  (see Rules). For a percentage it is the larger of the numerator's and the denominator's
  difference, and for a depth stat the largest bucket difference. So the mean error is always in
  shots or errors, never in percentage points.
- Gold has a value when the stat code gives one, whatever its confidence, with two exceptions. A
  landing map needs at least one point. A count where every possible item was left out, such as
  winners when nobody saw the last shot land, is unknown, not 0.
- If neither the run nor the camera has a calibration, only net errors, out errors and serve
  faults have gold values, because they need no bounce position. The notes list the video.
- The baseline rows use the same player-games as the stat they sit next to. If no other dev
  recording has a finished game with a gold value for the stat, there is no median and the
  baseline rows are `not measured`.
- The notes say how many finished dev gold games the medians come from, because `--gold-labeller`
  can leave only a few. A stat's own median uses only the games where gold has a value for it.
- `beats_baseline` is 1 when the stat beats the baseline and 0 when it doesn't. An interval from 0
  to 1 means the answer depends on which games were drawn.
- Coverage has one row per stat, including the landing map.

## Partner identity rows

- `partner_identity_near` and `partner_identity_far` are server accuracy over the matched
  rallies, paired by serve within 3 seconds, where the run names the server, split by the half
  the serving team stands in, as the M0 serve check splits them. Replays count, as in the
  serve-state rows.
- A run serve whose `conf` is below 0.5 has an unknown server (`Serve.conf`). It doesn't count
  against accuracy. `unknown_server_near` and `unknown_server_far` are the share of matched
  rallies whose server is unknown, so the margin can't reach the target by calling more serves
  unknown. Each framing has a ceiling on this share, set from the first dev measurement (#189):
  20% near and 25% far with all four corners in frame, 40% near and 25% far with corners cut. On
  dev the shares were 7.5% near and 13.7% far with all four corners in frame, and 27.3% near and
  11.3% far with corners cut. That measurement paired serves within 3 seconds too.
- Run ids pair with gold people per game before scoring, as the marker rows do. Each game takes
  the one-to-one pairing of p1 to p4 that agrees with the most matched serves with a named
  server. A tie keeps the most ids as they are. A swap that lasts a whole game isn't an error,
  because each person keeps their own photo, stats and reel. A switch in the middle of a game
  is. Like the marker rows, the pairing may cross teams, so a whole-game swap of the two teams'
  ids isn't an error here either. These rows don't use the recording's one team choice (see Team
  names). The serve-state rows do, so there a partner swap that lasts a whole game still counts,
  and so does a team swap that doesn't last the whole recording.
- Gold doesn't say which half a team stands in. Each gold game takes it from the serve
  formations in the run's `players.parquet`, from 1 to 0.15 seconds before each gold serve: the
  receiver's partner waits at the kitchen, so the half with nobody near the net serves. The
  majority over the game's gold serves, matched or not, gives team A's half for the whole game.
  The formation uses only where people stand, never the run's player ids, so a partner swap
  can't move a serve to the other half.
- A video with gold games and an `events.json` but no `players.parquet`, and a game where no
  serve shows a formation, are left out, and the notes list them. With no `players.parquet` on
  any video of the split, the rows say `not run`.
- Every row is also scored for each framing, as `partner_identity_near_all_corners`,
  `unknown_server_far_corners_cut` and so on, and each of those is split by camera setup. The
  framing comes from the calibration the run's `events.json` names (`dinkdata.court.framing`):
  `all_corners` when the four court corners project inside the image, otherwise `corners_cut`.
  A video whose run names no calibration is left out of the framing rows, and the notes list
  it. The partner-identity target is 95% for each team and each framing, on test (DESIGN 10).

## Foot rows

- Foot clicks (`foot_labels`) mark the 4 players on about 25 serve frames per video, each 0.575
  seconds before a serve: a pixel on the floor midway between the feet, or the player hidden or
  out of frame. Only frames with all 4 players marked count.
- The clicked pixels become court feet with the calibration the run's `events.json` names,
  because the run placed its feet with it. A clicked video whose run names none is left out of
  the error and missed rows, and the notes list it.
- The run's feet on a frame are the `players.parquet` rows with a `player_id` and a
  `foot_court`, except feet estimated from the hips (`estimated_foot`), which gold can't check.
  Clicked and run feet pair one to one by the smallest total distance, with no cutoff and
  without player ids, so an identity mistake shows up in the partner identity rows, not here.
- `foot_error_ft` is the median distance in feet over paired feet, rounded to 0.01 ft.
  `foot_error_ft_near` and `foot_error_ft_far` split the pairs at the net by the clicked foot.
- `foot_missed` is the share of visible clicked feet with no run foot left to pair. A foot the
  run only estimated from the hips counts as missed. A click the calibration can't place on the
  court, such as one above the horizon, is a calibration problem, so it is left out of the error
  and missed rows, and the notes count it. A clicked video with no `players.parquet` counts as
  all missed, and the notes list it. With no
  `players.parquet` on any video of the split, the error and missed rows say `not run`.
- `foot_out_of_frame` is the share of marked players that are out of frame. It needs only the
  clicks, so it has a value even when the run has no `players.parquet`. It is information: it
  says how often the camera loses a player at the serve.
- `foot_estimated` is the share of the run's feet on finished clicked frames that it estimated
  from the hips, as information.
- The intervals resample whole videos.
- `foot_click_agreement_ft` comes only from `dink eval agreement`. On frames both labellers
  finished, it pairs the feet both clicked by the smallest total distance and takes the median
  distance in feet. Both labellers' clicks map with the camera's latest calibration.

## Highlights rows

- `clips_with_whole_rally` is the share of clips that contain their whole gold rally and end
  before the next gold serve. It is the rule `check_highlights` applies to a clip and its own
  rally, run against the gold timeline. Each player's clip counts, so a rally cut into four
  reels gives four clips.
- A clip goes where the rally rows put its run rally. Its gold rally is the one gold rally in
  that gold game its run rally overlaps in time. This is neither rally pairing: the 1 s and 1.5
  s pads let a clip hold its whole rally when the run's edges are off by more than that, and the
  row measures the clip, not the rally edges. A clip whose run rally overlaps no gold rally of
  its game fails. So does one whose run rally overlaps two or more, because the run joined them
  and the clip shows more than one rally. Clips outside every gold game are left out of the
  share, and `outside_gold_games` counts them. A clip inside an unfinished full-event gold game
  without rally gold counts nowhere, as its rally doesn't.
- `outside_gold_games` is information, and its interval resamples videos.
- A `highlights.json` without an `events.json`, or with a clip that breaks `check_highlights`
  against the run's own rallies, stops the command.
- A video with gold games but no `highlights.json` has no clips to score, so it adds nothing to
  the share, and the notes list it. With no `highlights.json` on any video of the split, the
  rows say `not run`.

## Winner and ace clip rows

- These three `highlights` rows say how often a clip picked for a winner or an ace is right. A
  winner or ace clip has the reason `winner` or `ace` in `highlights.json`. The rows use only games
  with finished full-event gold, because rally gold has no hits.
- Gold's winners come from `judge_winner`, the stat code's own rule, run on the gold log with its
  bounces in feet. An ace is a winner whose last shot is the serve (DESIGN 3.3), so it counts as a
  winner here, and the rows don't check which of the two reasons a clip has. A replay has no
  winner, as in the stats.
- A clip goes to a gold rally as in the other highlights rows. A reel's player id pairs with a gold
  person per game, as in the partner identity rows, so a swap that lasts a whole game isn't an
  error. That pairing reads serves only. A player with no matched serve that names them keeps the
  run's id where it can, so in a very short game a swapped partner's clips can count as wrong.
- `winner_clips_right` is the share of winner and ace clips where gold has a winner or an ace by
  that player in that rally. A clip whose run rally overlaps no gold rally of its game, or more
  than one, is wrong. A clip is left out when gold can't tell whether that player's shot was a
  winner, for example because nobody saw it land. The target is 90%, provisionally. Both owners
  confirm or change it after the first dev result (#270).
- `winners_found` is the share of gold's winners and aces that have a winner or ace clip in that
  player's reel. A rally the reel shows for another reason only, such as a long rally, isn't
  found. It is information, because a full reel leaves some winners out on purpose. A video with
  full-event gold but no `highlights.json` counts its winners as missed.
- `winner_clips_with_whole_rally` is `clips_with_whole_rally` over the winner and ace clips only.
- `n` is the number of clips for the right and whole-rally rows, and the number of gold winners and
  aces for the found row. Few dev games have full-event gold, so read `n` before the share. The
  whole-rally row can have more clips than the right row, because it also counts the clips gold
  can't judge. The notes give the number of clips and how many of them gold can't judge.
- A run with no winner or ace clip on any video of the split is `not measured` in all three rows,
  because it doesn't pick them yet.
- None of the rows needs or shows a score (ADR 0019).

## Marker rows

- Named foot clicks (`named_foot_labels`) mark the 4 players p1 to p4 on about 25 frames per
  video, spread evenly through the gold rally time. Only frames with all 4 marked and inside a
  gold game count. Finished frames outside every gold game are left out, and the notes count
  them.
- The marker for a run id on a frame is where the renderer draws it: the last marker pixel of
  that id at or before the frame, from `players.parquet`. When the foot point comes from the
  ankles, the marker is on the floor below them, and a short gap in the ankles is bridged by a
  straight line (`docs/DESIGN.md` section 6.12). The rows read neither `highlights.json` nor the
  reel MP4, so they score every labelled frame as if its rally were a clip, and the selector can't
  change what they measure.
- The marker and the clicks are floor points, so both become court feet with the calibration
  the run's `events.json` names. A clicked video with `players.parquet` whose run names no
  calibration is left out of `marker_on_right_player`, and the notes list it.
- The marker is on a person when that person's click is the nearest visible click and at most
  3 ft away: about a body width plus the foot error pose estimation gives, and well under the
  gap between partners.
- Event gold and rally gold can mark one game with slightly different edges, so overlapping
  gold spans count as one game. For each game, the run's p1 to p4 pair one to one with the gold
  people: the pairing that puts the most finished frames on their paired person wins. When
  pairings tie, the run's own names win if they are among the tied ones. So a naming swap that
  lasts the whole game counts in the serve-state rows, not here, because the reel still shows one
  person throughout. A swap of the two teams that lasts the whole recording counts in neither.
  An id switch in the middle of a game fails the frames after it. An id that is never on anyone
  still pairs with the person left over, so its frames fail wherever that person is visible.
- `marker_on_right_player` is the share of judged player-frames where the marker is on the
  paired person. A frame for an id is judged when its paired person is visible. It fails when
  the marker is on someone else or on no one, including a marker left behind when its track
  ended, an id the run never names, and a marker the floor mapping can't place. A click the
  calibration can't place is left out, and the notes count it.
- `marker_player_not_visible` is the share of marked people on finished frames who are hidden
  or out of frame, as information. It needs only the clicks, so it has a value even when the
  run has no `players.parquet`.
- A clicked video with no `players.parquet` counts as all failed, and the notes list it. Its
  visible clicks are placed with the run's calibration, or else the camera's latest, and
  counted all when the camera has none, so a run never scores better by skipping a video. With
  no `players.parquet` on any video of the split, `marker_on_right_player` says `not run`.
  With no named foot clicks on the split, both rows say `not measured`.
- The intervals resample whole videos. The target is 95% for each camera setup, for M3. Both
  owners set it after the M2 test read (#224).

## GPU time rows

- The seconds come from each video's `run.json`, which `dink run` writes. Only stages with the
  status `ok` count. A failed stage doesn't, and neither does a `skipped` one, whose files came
  from another run.
- `gpu_seconds_per_video` sums a video's stages that ran on CUDA and averages the videos.
  `gpu_seconds_{stage}`, such as `gpu_seconds_players`, is the mean for one stage, and appears
  only when that stage ran on CUDA.
- `cpu_and_mps_seconds_per_video` does the same for every stage that ran on a CPU or on MPS, so
  a run on a Mac never passes for GPU time.
- A video with no such stage is left out of a row rather than counted as 0. `n` is the videos
  counted. When some of a video's files were copied from another run, its total holds only the
  stages this run ran, so compare the stage rows instead.
- No gold is needed, so every video of the split in the run counts. A video whose run folder has
  no `run.json` is left out, and the notes list it. So is one whose `run.json` names another run,
  as in a folder copied by hand. `dink run` updates it. A `run.json` that names another
  video stops the command, because the folder's other files may be that video's too. So does an
  invalid one. When no video has a `run.json` of its own, the rows are `not measured`.
- These rows aren't the cost per video. They count the clock time of each stage that ran on
  CUDA, with its decoding and file writes. They leave out the CPU stages, setup and idle time
  on the same pod, which the pod still bills.
- Every row is information, and its interval resamples videos.

## Comparing two runs

`dink eval --run <new> --against <old>` prints each metric's old and new value with both
intervals, the change and a verdict. Nothing is scored again. The numbers come from each run's
latest eval on the split, and the output says which eval that was. Runs that share no split are
refused. `--split` is needed only when both runs were scored on dev and on test.

- A setup is worse by more than its interval when its new value is past the bad end of the old
  run's interval. A smaller loss is "worse, within interval".
- A gain is "better" when the new value is past the good end of the old run's interval. A smaller
  gain is "better, within interval", because it can be noise.
- The verdict on the `all` line covers the whole metric. It is "better" or "better, within
  interval" only if the total improves and no setup is worse by more than its interval. A setup
  measured in only one of the evals can't be checked, so the metric gets no verdict instead.
- A setup with 2 or fewer games gets a warning, and so does a total with 2 or fewer games. Such a
  setup never stops a metric from being better. The `all` line names it if it is worse by more
  than its interval or is measured in only one eval.
- The games are the recordings on that setup with the gold the metric uses, because a recording
  usually holds one game. Calibration needs no gold, so it counts calibrations. Rows don't record
  which gold recordings a metric left out. If a run skipped some, check the game count of rows
  over matched items or shipped stats by hand.
- Each scorer declares whether its metrics are better when higher, better when lower, or only
  information. A metric that declares nothing gets no verdict.
- A row that isn't `ok` in both evals is listed under the table. Rows that neither eval measures,
  for the same reason, share one line. If the evals used different gold versions, the output
  lists the differences.

## Gates

| Gate | Requirement | Milestone |
|---|---|---|
| Partner identity | Measured for near and far teams, with a target agreed before M2 starts | M0 spike |
| Serve states | Server identity right at 95% or more of the serves with a named server, for near and far teams and for each framing, with the share of unknown serves under its ceiling: 20% near and 25% far with all four corners in frame, 40% near and 25% far with corners cut (#189) | M2 |
| Rally winners, settled | The winning team matches gold on at least 95% of settled test rallies, where the other team or the same server serves next, provisionally. The table also reports the share of test rallies that are settled, and the accuracy on unsettled rallies and on each game's last rally, which don't gate yet | M2 |
| Rallies found | The run finds the serve of at least 90% of real rallies within 3 seconds on low cameras, 95% on high ones and 95% on diagonal ones, and at most 10% of its rallies are false over all cameras. Provisional until the review under M3 rally and winner goals | M3 |
| Rally winners, used | The winning team matches gold on at least 95% of the used winners in real rallies, over all cameras. A winner is used when its rally's `conf` is above 0.5. Provisional until the review under M3 rally and winner goals | M3 |
| Game boundaries | The start and end are right in at least 90% of recordings. Set from the M2 test read (#224) | M3 |
| Marker | On the right player in at least 95% of judged player-frames, for each camera setup. Set from the M2 test read (#224) | M3 |
| Rally reels ship | At least 95% of clips contain the whole rally | M2 |
| Ball v1 | Recall and precision of at least 90% at 10 px on test frames with a clicked or hidden ball | M2 to M3 |
| Ball stats ship | Each stat off by at most 1 in at least 90% of test player-games, better than the baseline, and at or above the coverage floor for each setup | M3 |
| Events | F1 no more than 0.03 below human agreement, provisionally: at least 0.956 for hits and 0.924 for bounces (ADR 0022) | M3 |
| Beta | A week of reviewed games in which reviewers change fewer than 1 stat in 10 | M4 |
| Cost | Measured compute plus bandwidth under $0.01 a video on the chosen provider | M4 |

The M2 gates were read on test once, on 27 December 2026 (#224): run `m2-test-69f20d2`, 37 games.
Both owners accepted the result, misses included. Fixes are tuned on dev, and nobody looks for
causes in the test games. The table has the second score of that run, from 28 December 2026.

| M2 result on test | Needed | Test, with the 95% interval |
|---|---|---|
| Clips with the whole rally | 95% | 78.4% (69.4 to 86.2): low 81.6%, high 70.1%, diagonal 81.9% |
| Server identity, all corners in frame | 95% | Near 92.7% (84.3 to 98.6), far 90.6% (80.4 to 98.5) |
| Server identity, corners cut | 95% | Near 92.3% (86.7 to 96.6), far 99.0% (97.8 to 100) |
| Unknown servers, all corners in frame | At most 20% near, 25% far | Near 14.9%, far 12.6% |
| Unknown servers, corners cut | At most 40% near, 25% far | Near 39.3%, far 9.5% |
| Rally winners, settled | 95% | 77.9% (72.0 to 83.3) |
| Ball at 10 px | 90% | Precision 88.4% (78.7 to 95.9), recall 88.4% (77.2 to 97.2) |
| Marker on the right player | None then, 95% in M3 | 82.7% (71.5 to 92.2): low 63.1%, high 95.8%, diagonal 90.2% |
| Game boundaries | None then, 90% in M3 | 18.9% of 37 (8.0 to 32.4) |

No camera setup meets the reel gate, so no reel is ready to ship. `dink run` still makes reels for
every camera, for the prototype. Serve stats ship only for the far team with the corners cut
(`docs/STATS.md`, Serve stats by framing and end).

The run was scored twice, because the studio had saved some rally labels late (K20). Both owners
agreed on the correction rules before anyone saw the second score. The run, its code and the eval
code stayed the same, and only label times changed. Of the 24 test games marked by hand, 21 got new
label versions with the video's start time taken off, and 3 start at 0. The other 13 started from
Claude's drafts. Their labels failed the agreed check against exact frames, so both scores used them
as they were, with about 111 of their 892 marks probably late.

| Second score, by how the labels were made | 24 games marked by hand | 13 games drafted by Claude |
|---|---|---|
| Clips with the whole rally | 89.8% (85.2 to 93.9) of 578 | 58.9% (43.5 to 74.0) of 338 |
| Serves found within 3 s | 77.9% (71.5 to 83.8) of 1,047 | 63.7% (52.8 to 75.1) of 433 |
| Rally winners, settled | 78.7% (70.9 to 85.3) of 573 | 75.8% (64.7 to 84.5) of 207 |

The two groups are different games, so the table can't say how much of the gap comes from the
labels. Neither group meets the reel gate. The first score gave 78.2% of clips with the whole rally
and 78.6% of settled winners, and every gate gave the same verdict. `eval/m2-test-69f20d2.csv` in R2
keeps both scores, and #224 has the details.

The 13 drafted games are corrected since 28 December 2026 (#302), after both scores. Marti set every
rally start, rally end, game start and game end again from the picture, without opening the run or a
reel of any of them. Of the 432 rallies that stayed, 413 starts and 431 ends changed, by a median of
0.20 s and 2.20 s earlier. In the 2 of these games with full-event gold, the new starts and the new
ends are a median 0.00 s from the exact frames, on 49 of 51 rallies each. The M2 result stays as it
is, and the M3 test read uses the new labels.

### M3 rally and winner goals

Both owners agreed on #272 to replace the M3 goal of 95% of winners right on all rallies. It
couldn't be reached on dev, because the ball or the serves name the right winner in only 88.8% of
the rallies the run finds. It counted an unknown winner as wrong, which rewards guessing. It also
left out the rallies the run missed.

| Goal | Limit | Kind |
|---|---|---|
| Real rallies found, by camera setup | At least 90% low, 95% high, 95% diagonal | Gate |
| False rallies, over all cameras | At most 10% of run rallies | Gate |
| Used winners right, in real rallies, over all cameras | At least 95% | Gate |
| Real rallies with a used winner, over all cameras | At least 70% | Target we report, not a gate |

- A real rally is found when the run has a serve within 3 seconds of its serve, as in
  `serves_found_within_3s`.
- A false rally is a run rally that starts inside a scored gold game and pairs with no gold serve
  within 3 seconds. The false share is 100% minus `serves_correct_within_3s`.
- A winner is used when the run rally names a winning team, isn't a replay and has a `conf` above
  0.5.
- The winner gate judges used winners in run rallies that pair by serve with a gold rally whose
  winner is known, after the recording's one team choice. False rallies count in the rally goal
  instead.
- The share with a used winner is over every gold rally with a known winner, missed ones included.
  It is a target because meeting the rally goal alone would bring it to only about 63%.
- Every table shows both winner numbers by camera setup. Beside them, as information, it shows the
  share of used winners that are right when those in false rallies count as wrong, and the
  all-rallies number, which is `accuracy`.
- The `rally_winners` rows are `used_accuracy` for the gate, `used_share` for the target and
  `used_accuracy_with_false_rallies` for the number with false rallies.

Both owners review these limits once, after the rally model's first dev result and before the M3
test read. Then the limits are fixed. The review compares the model with today's rules on the 28 dev
tuning games:

| | Dev before the model | Halfway | Goal |
|---|---|---|---|
| Real rallies found, low | 85.2% | 87.6% | 90% |
| Real rallies found, high | 91.9% | 93.5% | 95% |
| Real rallies found, diagonal | 94.7% | No worse than before | 95% |
| False rallies, all cameras | 14.6% | 12.3% | 10% |

- If the model reaches the goal, both owners confirm the limits.
- If it gets at least halfway on low, high and false rallies, and is no worse on diagonal, the
  limits stay and we keep improving it.
- Otherwise we stop, find out why, and choose between idea B of #328 and lower limits.
- If a winner number has to give, the 70% target is lowered before the 95% gate.
- A goal missed on test is reported as missed.

## Rules

- Nobody trains or tunes on test data. Training uses silver labels only, and gold never trains.
- Test sets come from whole held-out facilities, covering every camera setup.
- Every change to a model, threshold or rule includes the eval table from before and after,
  with 95% confidence intervals. Intervals come from a bootstrap that resamples whole games,
  because rallies and events inside one game are not independent.
- A change counts as better if the total improves and no camera setup gets worse by more than
  its interval. Results for a setup with only about 2 test games are a warning, not a verdict.
- The baseline for a count stat predicts one median count for every player-game. Training
  games have no gold events and players don't carry over between recordings, so the median
  comes from the dev gold player-games. Scoring dev itself leaves out every game of
  the recording being judged, because they have the same players.
- A stat beats the baseline when its off-by-1 share is higher, or the shares tie and its mean
  error is lower. For a stat that is 0 to 2 in nearly every player-game, the baseline's share is
  close to 100%, so the mean error decides.
- "Off by at most 1" compares the value of a count stat, the numerator and the denominator of a
  percentage, and each bucket of a depth stat. The landing map is judged through bounce
  position error instead.
