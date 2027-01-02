# Known issues

Bugs and design mistakes found in DinkData's code. Check this file before working in an area,
and add an entry when you find a new one. When an issue is fixed, set its status to Fixed and
link the PR. Don't delete entries.

The prototype's problems are summarised in ADR 0001.

| ID | Area | Problem | Severity | Status |
|---|---|---|---|---|
| K1 | CI | The gitleaks pre-commit hook scans only staged changes, so in CI it checks nothing | Medium | Fixed (#205) |
| K2 | Video | On macOS, OpenCV and PyAV each bundle FFmpeg, and importing both prints duplicate-class warnings | Low | Open |
| K3 | Data | Two people running `dink ingest` at the same time can lose catalog and id-map rows | Medium | Fixed (#86) |
| K4 | Studio | One labeller saving on two Macs while R2 is down can leave a version that never uploads | Low | Open |
| K5 | Court | About 1 in 20 low down-the-line fits with points on every court line takes 5 to 10 s | Low | Open |
| K6 | Players | With serve times from the ball, the serve detector puts 87% of gold serves within 3 s but only 61% within 0.5 s (17 tuning cameras, #304) | High | Open |
| K7 | Players | A missed first serve can leave the two partners of a team swapped | High | Open |
| K8 | Players | Serve-rule rally ends run about 20 s past the gold end, and with the ball rule only 22% of 775 gold rallies on the tuning cameras have both ends within 0.5 s (#304) | Medium | Open |
| K9 | Court | The lens model can't fit one camera, so its near baseline is off by up to about 30 px | Low | Open |
| K10 | Stats | A game with no detected events ships error counts, and sometimes winners, as 0 | High | Fixed (#177) |
| K11 | Stats | Counts by unknown hitters show which team won in `stats.json`, though not in the report | Low | Open |
| K12 | Report | Percentages of a few serves, though rounded to 10%, can still narrow down how many a player hit | Low | Open |
| K13 | Stats | The landing map marks an out error on an unreviewed close call that the out error count leaves out | Low | Fixed (#175) |
| K14 | Ball | The tracker misses the ball at many hits, and can take a head for the ball | High | Open |
| K15 | Eval | Test eval scores the agreement game against Marti's hand labels, not Robby's reviewed version | Medium | Fixed (#199) |
| K16 | Events | The decoder leaves many end reasons null. The rule spotter, which read a bounce just in front of a player as a hit, is deleted (#284) | High | Open |
| K17 | Data | The nightly backup fails on unchanged files that `put_if` saved, and prints their paths in the public log | Medium | Fixed (#243) |
| K18 | Eval | Gold serve times that aren't corrected yet (K20) are often about 0.5 s late, so a serve timed right can miss the 0.5 s window of the rally rows | Medium | Open |
| K19 | Studio | A gold rally saved with its winner deleted can reopen as reviewed without a winner | Low | Fixed (#332) |
| K20 | Studio | Rally labels are late by the time of the video's first picture, up to 1.03 s, because the page saved the browser's clock | High | Studio and most labels fixed, 5 held-out dev cameras open |
| K21 | Events | The trained spotter can find a hit just before the serve, because no label covers those frames | Medium | Fixed (#291) |
| K22 | Stats | Serve in % and return in % leave out a shot that hit a wall first, and can count one that landed on the hitter's own side as in | Low | Wall shots fixed (#278), own side open |
| K23 | Players | On a GPU pod the pose model runs on the CPU with too many threads, and `run.json` counts its time as GPU time | Medium | Threads fixed (#300), CPU and `run.json` open |
| K24 | Players | The run can name the server's partner as the server, with a high `conf`, when both stand on one side of the centre line | Medium | Open |
| K25 | Studio | A gold rally saved unfinished can reopen as reviewed after its rally gold is corrected, with the old winner, start or end | Medium | Fixed (#336) |
| K26 | Players | `foot_court` reads the ankles as floor points, so far players are placed too far away, by more than 3 ft at the far end of low cameras | Medium | Marker fixed (#297), `foot_court` open |
| K27 | Players | The run can give two partners each other's name for a while, when a track jumps from one to the other or when they dress alike | Medium | Most fixed (#297), partners dressed alike open |

## K1 · Gitleaks doesn't scan in CI

- Where: `.pre-commit-config.yaml` and `.github/workflows/ci.yml`
- What: the gitleaks hook checks staged changes. CI runs pre-commit with `--all-files`, where
  nothing is staged, so secrets in a PR would only be caught on the author's machine.
- Fix: fixed in #205. The `lint` job runs `gitleaks git` over every commit behind the PR.

## K2 · OpenCV and PyAV both bundle FFmpeg on macOS

- Where: the `cv` extra in `pyproject.toml`, and any process that imports `cv2` and `av`
- What: each wheel ships its own `libavdevice`. On macOS, importing both prints `objc` warnings
  that the classes `AVFFrameReceiver` and `AVFAudioReceiver` are implemented twice, and that
  this may cause crashes. Those classes capture from cameras through AVFoundation, which we
  don't use. Reading files works, and the reader's tests pass with both imported. Linux is not
  affected.
- Fix: none yet. If a crash shows up, keep OpenCV out of video reading (the reader uses PyAV)
  and import `cv2` only in processes that need it.

## K3 · Parallel ingests lose catalog rows

- Where: `src/dinkdata/data/ingest.py`. `ingest` reads the catalog and id map at lines 176-177
  and writes them at lines 223 and 241. `choose_split` is at line 102.
- What: ingest reads `catalog/catalog.parquet` and `catalog/id_map.parquet` when it starts and
  overwrites both when it ends, a few minutes later. If another ingest writes them in between,
  its new rows are lost. The video and its frames stay in R2, but the game has no catalog row,
  and its id-map row may be gone too. Lost rows also break `choose_split`, which takes a game's
  split from its facility's catalog rows. If the lost row was the facility's only one, the next
  ingest from that facility looks like a new facility and accepts any `--split`. A test
  facility's games could then land in dev or train.
- Fix: fixed in #86 for #79. Ingest now updates each catalog file with a conditional write through
  boto3. It reads the file and its ETag, adds its row to what it read, and writes only if the
  ETag is unchanged (`If-Match`), or only if the file is still missing (`If-None-Match: *`).
  When another ingest wrote first, R2 refuses the write and ingest reads again, up to 5 times.
  The split check runs again on each try, so the second of two first ingests from a new
  facility fails with the split error instead of giving the facility a second split.
  `dink catalog sync` (#37) must write the catalog the same way.

## K4 · Studio uploads compare file names only

- Where: `src/dinkdata/studio/sync.py`, `push` and `pending`
- What: the studio treats a label file as uploaded when R2 has a file with the same name. Say
  one handle labels the same video on two Macs while R2 is unreachable. Both write `v3`, and
  when R2 comes back the first upload wins. The other `v3` never uploads, and its page says R2
  is up to date. Each Mac pulls R2 before it saves, so this needs both Macs and an outage.
- Fix: none yet. Label each video on one Mac. A fix would compare sizes or hashes and save the
  losing file as the next version.

## K5 · A slow fit when one start gets stuck

- Where: `src/dinkdata/court/solver.py`, `_fit` and `PLAIN_MAX_EVALUATIONS`
- What: the solver fits from two starts. On about 1 dtl_low synthetic camera in 20 with line
  points on all 8 lines, the homography start's plain pass gets stuck and runs to its
  500-evaluation cap before the other start's fit wins. That takes 5 to 10 s, against about
  0.8 s for a normal fit, so the calibrate page waits after F. The fit is still right.
- Fix: none yet. Handing a capped plain pass to the robust pass made it worse (28 to 30 s),
  because the robust pass then runs to its own 2000 cap. An analytic Jacobian, or stopping a
  start whose cost stays far above the other start's, are the next things to try (#95).

## K6 · The serve detector misses many serves and places most more than 0.5 s off

- Where: `src/dinkdata/players/formation.py`, `find_serves` and its constants
- What: on the one calibrated dev video, the first real run found 40 serves against 44 gold
  rallies. Only 19 lie within 3 s of a gold serve, and 25 gold serves have none. Of those 19,
  the median start is 1.53 s after the gold start, and only 3 are within 0.5 s. The server and
  side are right at 17 of 19, once K7's swap is undone. `DEEP_FT`, `KITCHEN_FT`,
  `MIN_FORMATION_S` and `SERVE_LEAD_S` were first guesses that no real video had tuned.
- Tuned (#160): all five constants, on the 23 dev videos with rally gold from 19 calibrated
  cameras, which hold 819 gold serves. The pick came from a small grid on 14 of the cameras and
  was checked on the other 5. Detected and gold serves pair one to one. The share of gold
  serves with a detected serve within 0.5 s went from 11% to 29%, and within 3 s from 52% to
  70%. The share of detected serves with a gold serve went from 10% to 29% within 0.5 s, and
  from 47% to 70% within 3 s. On the 5 held-out cameras, gold serves found went from 16% to
  28% within 0.5 s, and from 59% to 78% within 3 s.
- What is left: with the tuned constants, the formation's last frame comes 0.9 to 4.3 s after
  the serve (10th to 90th percentile), so no `SERVE_LEAD_S` puts most serves within 0.5 s. That
  needs a signal at the hit itself, such as the ball or the server's pose. The dev numbers are
  no longer an unbiased report, so the test split is the held-out check.
- Serve times from the ball (#188): `serve_time.py` timed each serve at the first ball flight
  that leaves the server's box during the formation, and kept the formation's time when no
  flight does. Tuned on the same 14 cameras and checked on the same 5. On the 23 dev videos the
  share of gold serves with a detected serve within 0.5 s went from 29% to 39%: 23% to 30% on
  low down-the-line cameras, 29% to 42% on high ones and 42% to 48% on diagonal ones. Within
  3 s it stayed at 70%. About a third of serves get a ball time. The rest keep the formation's
  time, because the tracker misses the ball near the server (K14). A fallback to the server's
  fastest wrist was tried and timed fewer held-out serves within 0.5 s at every speed
  threshold, so it isn't used.
- New formation rules (#233): on the 14 tune cameras, 54% of missed serves came from a player
  missing from the file, mostly the near receiver, and 77% of false serves were formations
  between rallies. So a formation now counts without the receiver, the receiver stands on the
  baseline or behind it, their partner may stand up to 20 ft from the net, and of two
  formations less than 7 s apart only the later one is a serve. With formation times, the share
  of gold serves found within 3 s went from 67% to 79% of 602 on those cameras: 54% to 72% on
  low down-the-line cameras, 72% to 82% on high ones, and 88% on diagonal ones, as before. The
  share of detected serves inside gold games that are correct went from 68% to 79%. On the 5
  held-out cameras, all high ones, found went from 78% to 88% of 217 and correct from 78% to
  88%. They were scored just before a last fix that moved 1 of their 221 serves. With ball
  times, on all 23 videos, found went from 70% to 79%, correct from 70% to 80%, and found within
  0.5 s from 39% to 44%. The new serves on low cameras are harder to read: of the serves found
  there with ball times, 149 of 164 name the right team, against 124 of 130 before.
- What is left after #233: on the 14 tune cameras 127 gold serves are still missed. In 61 a
  player is missing for half the window or more, 44 of them on low cameras. In 50 all four are
  seen but no formation lasts long enough. In 16 the formation is found more than 3 s off. Of
  the 123 false serves, 100 are between rallies. The rules now end a formation earlier, so
  `SERVE_LEAD_S` puts serves too early. With formation times, found within 0.5 s fell from 29%
  to 27%. #223 left the lead alone: with its two fixes in, 1 of 439 reel clips on the 14 tune
  cameras fails because the rally starts late, which is too few to tune on.
- Not used (#233): reading a formation without the receiver's partner. It matched 27 more gold
  serves within 3 s and added none with the right half and side, because the team that stands
  back may also be receiving. A time match alone can't show that, so check the half and
  side when tuning on it.
- One near serving player out of view (#239): on low cameras, 56% of serves were missed when the
  server or their partner was out of view, against 15% when only the receiver was. So a
  formation now also counts with one near serving player, when the far receiver is back and
  their partner stands at most 14 ft from the net. With formation times, on the same 14
  cameras, found within 3 s went from 475 to 485 of 602 (79% to 81%), and from 172 to 181 of 240
  (72% to 75%) on low cameras. Correct stayed level, 79.4% to 79.8%. The rule finds 13 new serves,
  all with the right half and side, and 11 of them are on two low cameras. It loses 3. In two, a
  formation with one near player during the rally drops the real serve before it by the 7 s
  rule. In the third, frames with one near player read the other side and split a short
  formation. On the 5 held-out cameras, all high ones, found went from 190 to 196 of 217 and
  correct from 190 of 216 to 196 of 223, with 6 new serves on the right half and side and none
  lost. With ball times, on all 23 videos, found went from 79% to 81%, correct stayed at 80% and
  found within 0.5 s at 44%. In the eval's partner rows for the tune cameras, near serves with
  an unknown server went from 5 of 24 to 6 of 25.
- Reel clips after #239: clips that show the whole rally went from 79.1% to 82.3% on the tune
  cameras, but from 81 to 78 of 120 on the held-out ones. The drop comes from one recording. A
  false serve there used to run on through a missed real rally, so its clip showed that rally.
  The real serve is now found, the false one ends where it starts, and the reels still pick the
  false one. In another clip the new serve is real, but the rally ends 4 s too early (K8).
- How sure #239's gain is: when the limit is picked again on 13 cameras and scored on the one left
  out, found is still higher, at 485 to 489, but correct is 79.0% to 79.3%, slightly below the
  79.4% before. The 14 ft limit was picked after seeing the tune results.
- What is left after #239, on the 14 tune cameras: 117 gold serves are still missed. In 51 a
  player is missing for half the window or more, 34 of them on low cameras. In 49 all four are
  seen but no formation lasts long enough. In 17 the formation is found more than 3 s off. Of
  the 123 false serves, 97 are between rallies. Many near players are fully outside the picture,
  which only the camera's place can fix.
- False serves (#223): players also line up as if to serve between rallies. With the v7 tracker,
  serves with no ball in the 3 s after them are now dropped. On the 14 dev cameras that aren't
  held out, the rule drops 26 of the 92 detected serves with no gold rally. It also drops 11 of the
  550 whose rally overlaps a gold one. Clips with the whole rally went from 327 of 352 (92.9%) to
  365 of 382 (95.5%): 87.0% to 92.6% on low down-the-line cameras, 95.1% to 95.3% on high ones and
  95.4% to 99.1% on diagonal ones. The other 66 false serves have a ball after them and need
  another sign.
- Final check of the false-serve rule (#223): clips with the whole rally went from 73 of 86 (84.9%)
  to 95 of 102 (93.1%) on the 5 held-out cameras, all high ones, and from 400 of 438 (91.3%) to 460
  of 484 (95.0%) on all 19 dev cameras. On 3 new low games that nothing was tuned on (#242) they
  went from 46 of 68 (67.6%) to 56 of 80 (70.0%). On all 19 dev cameras, correct serves within 3 s
  went from 81.6% to 85.9%, and found ones from 82.8% to 82.4% of 853. Found within 0.5 s stayed at
  44.7%.
- Serves from the ball (#263): `players/ball_serves.py` adds a serve where the ball leaves the back
  of the court after a pause, though no formation shows it. On the 17 tuning cameras, with each one
  left out in turn, found within 3 s went from 617 to 677 of 775 (79.6% to 87.4%), and correct from
  83.7% to 82.2%. Settled gold rallies with the right winner went from 346 to 374 of 548 (63.1% to
  68.2%). The settled winner row counts only rallies whose serve was found, and it went from 79.2%
  to 78.7%, because the serves found this way are harder to name. High cameras lost more than 2
  points there (83.1% to 80.7%), on correct serves (84.7% to 81.8%) and on whole-rally clips (97.7%
  to 95.5%), which Marti accepted. The settings that ship were picked on all 17 cameras, and lose
  less than 2 points on each setup there.
- Serves from the ball have an unknown server (#263). Naming the player on the serving side was
  right for 13 of 26 near serves and 13 of 22 far ones, and took server identity from 95.0% to
  89.9% near and from 95.8% to 93.2% far. Without names both stay where they were, and Marti
  accepted more unknown servers: 31.3% to 39.2% near and 10.5% to 16.2% far. With corners cut the
  near share is 45.4%, over the 40% ceiling, and with all corners in frame it is 27.6% near and
  25.2% far, over the 20% and 25% ceilings. Near was already over at 21.5%. #264 brought all four
  back under their ceilings (K7).
- What #263 leaves: 98 of the 775 gold serves are still missed. A game's first and last serves are
  never added, because the ball only fills gaps between found serves. The false serves it adds are
  balls sent over the net between rallies. Asking for more play after the trip removes some of
  them, but loses more right winners than it saves. A low camera's sight lines can't tell a low
  ball in mid-court from one at the baseline, so there some trips start further in than they read.
  Such a trip can add a false serve or mark a right winner as doubtful.
- Timing on the corrected labels (#304): the shares within 0.5 s above were measured on labels that
  were late (K20), and so were the tuned times. On the 17 tuning cameras with corrected labels, the
  serve now goes 0.7 s before the ball's last sighting near the server, not 0.3 s (`HIT_LEAD_S`).
  With each camera left out in turn, serves found within 0.5 s went from 388 to 467 of 775 (50.1% to
  60.3%): 47.2% to 55.1% on low cameras, 46.5% to 60.9% on high ones and 66.4% to 74.4% on diagonal
  ones. Within 3 s it stayed at 87%. `SERVE_LEAD_S` kept 2.25 s on all 17 picks.
- The right flight (#328): serves were timed at the first ball flight that leaves the server's box,
  often a bounce before the serve or a ball sent back between rallies. Now the serve is the last
  flight over the net, and of such flights less than 4 s apart the first one is the serve
  (`serve_time.SAME_RALLY_S`). On the 17 tuning cameras, with #331 and the Viterbi decoder (#325),
  missed rallies (no found serve within 3 s of the gold one) went from 100 to 84 of 775: 64 to 56 of
  379 on low cameras, 26 to 21 of 271 on high ones and 10 to 7 of 125 on diagonal ones. False
  rallies (no gold serve within 3 s) went from 144 to 126, serves within 0.5 s from 513 to 536, and
  settled winners from 390 to 403 of 548. Whole-rally clips went from 93.5% to 93.8%. None of these
  got worse on any camera setup. End reasons barely moved. On the 3 games with full event labels the
  run gave 44 of 101 before and 45 of 102 after, and 33 and 34 of those were right. Before the
  events stage moves the starts, the new times put 493 serves within 0.5 s, and 492 with each camera
  left out in turn. The rule was made after a look at the same games, so a new game may gain less.
  On the 10 silver games, which didn't tune it, 1 of the 15 missed rallies is found and 1 of the 27
  extra ones is gone.
- What #328 leaves: of the 363 right serves timed by the ball, 25 have a second flight. 14 kept their
  time, 8 moved closer to the serve and 3 further from it. Of the 3, one stays within 0.5 s, one moved
  onto the next real serve, and one is now timed at the server's next shot, 4.7 s late, because that
  shot came more than 4 s after the serve. Three cases stay wrong. When the serve's own
  trip over the net isn't seen, a later shot of the server can time it. When none is seen over the
  net, a bounce or a toss can. And a ball sent back less than 4 s before the serve is taken for it.
- Not used (#265): dropping false serves by a second sign. On the 17 tuning cameras with corrected
  labels, after #263, #264 and #304, 143 of the 818 serves in gold games are false, 120 from
  formations and 23 from the ball. Removing all of them would take settled winners from 391 to 404 of
  548. No ball crossing the net near a formation is a weak sign: the strictest test marks 82 false
  serves and 90 real ones. Tests that also asked for a short ball path, or for the same formation
  again next, were tried with each camera left out in turn. Serves correct went from 82.5% to 84.0%,
  but serves found went from 675 to 669 of 775 and settled winners from 391 to 386, with high cameras
  losing 2.2 points. So the rules stay as they were.
- Two rules for a later try (#265). Of two formations less than 7 s apart, keep the one the ball
  crosses the net after, where today the later one always stays. Left out, settled winners go from
  391 to 396 and serves found from 675 to 679, but it removes almost no false serves. Together with
  dropping a formation that has no crossing and comes again with the same half and side, settled
  winners reach 399 and serves correct 84.2%. That pair was chosen after seeing the results, so it
  needs new cameras to check it. Both gains are small enough to be chance.
- Starts moved to the serve (#322): the events stage now moves a rally's start back to a clear serve
  in the 1.0 s before it (DESIGN 6.8). On the 10 silver games, serves with a run rally that starts
  within 0.5 s went from 95 to 104 of 140, and within 3 s they stayed at 126. About 55 of the 65
  moved starts land within 2 frames of the serve. On the 3 full-event dev games, serves found
  within 0.5 s went from 60.7% to 68.8% of 112. A start that is too early, or more than 1.0 s too
  late, stays as it was.

## K7 · A false or missed first serve swaps ids

- Where: `src/dinkdata/players/naming.py`, `name_players` and `_first_serve`
- What: p1 to p4 used to come from the first detected serve. On the dev run a false serve came
  first, served by gold's p4, and every id came out swapped team for team (p1 with p4, p2 with
  p3). The eval scored server, team and partner identity as 0. #161 names the players from the
  first serve that later serves confirm. That fixes the teams. On the same extraction, all 19
  detected serves within 3 s of a gold serve now have the right team, against 0 before. The
  partners in team A are still swapped. The detector missed gold's first three serves, and none
  of the first three it found was served by gold's p1, so the rules can't tell which partner
  served first. Server ids are right at 7 of 19 serves, against 0 before. With the partner swap
  undone they would be right at 17 of 19.
- Fix: done for a false first serve. A missed first serve needs the detector to find it (K6).
- #189: the eval now pairs run ids with gold people per game before scoring partner identity,
  so a swap that lasts a whole game, as here, no longer counts as an error. Each person keeps
  their own photo, stats and reel. A switch in the middle of a game still counts. A server
  whose colours fit their partner's profile better than their own became unknown
  (`serve.conf` below 0.5) instead of named wrong. On 23 dev videos, with 573 detected serves
  paired with gold serves within 3 s, named servers are right at 120 of 120 far and 107 of
  111 near serves with all four corners in frame, and at 118 of 126 far and 123 of 125 near
  serves with corners cut. Before, they were 128 of 138, 115 of 119, 118 of 133 and 151 of
  154.
- #201: a run can still name the two teams the other way round for a whole recording. The eval now
  allows one team swap per recording in the serve-state, rally-winner, hitter, stat and coverage
  rows. Swapped partners still count as wrong there.
- After #189 the far team on cameras that cut the corners was at 93.7%, below the 95%
  target, with 8 errors in 3 games. Serve times were off by up to a few seconds (K6), and with
  a 1.5 s pairing the same cell was at 89 of 90, so part of it was the pairing.
- #264: `players/server_names.py` names the servers of a game together, from the colours of every
  serve (DESIGN 6.6 step 6). On the 17 tuning cameras and the start times corrected on 28 December
  2026, with each camera left out in turn, unknown servers went from 36.1% to 20.3% near and from
  15.9% to 7.2% far. Named servers are right at 251 of 263 near (94.8% to 95.4%) and 308 of 320
  far (95.9% to 96.2%). With all corners in frame 16.4% near and 7.6% far are unknown, and with
  corners cut 22.4% and 7.1%, all under the ceilings.
- What is left after #264: most unknown servers on those cameras are serves that only the ball
  shows, 36 of the 64 near ones and 22 of the 24 far ones. Of the 26 wrong names, 17 are at serves
  with a wrong team or side. Low cameras have the most of both: 25.7% of their near servers are
  unknown, and named ones are right at 92.7% of 110.
- On test (#224) that same pair is the only one that passes, at 99.0% of 313 serves. With the
  corners cut, near servers are right at 92.3% of 195. With all corners in frame, near servers are
  right at 92.7% of 165 and far ones at 90.6% of 202. Those three get no serve stats until a later
  test read passes them (`docs/STATS.md`).

## K8 · Serve-rule rally ends are about 20 s late

- Where: `src/dinkdata/players/rallies.py`, `rally_end` without `ball.parquet`
- What: without a ball track a rally runs to the next serve formation, which starts about 20 s
  after the gold end on the dev run. The eval paired a rally only when its start and end were both
  within 0.5 s, so 1 of 44 paired, and every row over paired rallies (serve states, winners,
  partner identity, and before #192 clips with the whole rally) was scored on that one rally. Since
  #254 the serve state, winner and partner identity rows pair by serve time within 3 s, so a late
  end no longer takes a rally out of them. The rally rows still need both ends.
- Fix: the ball-gap end (DESIGN 6.6 step 9) once the ball stage writes `ball.parquet`.
- Ball rule (#188): `dink run --rally-end ball` ends a rally at the last real ball detection
  before a 1.5 s gap. With the ball stage and serve times from the ball, rallies with start and
  end both within 0.5 s went from 6.7% to 9.4% of 853 gold rallies on dev: 5.0% to 7.9% on low
  down-the-line cameras, 8.6% to 11.5% on high ones and 2.4% to 4.0% on diagonal ones. The
  serve rule still pairs 1 of 853. Most ends are off because the tracker loses the ball before
  the rally ends (K14), so the gap ends the rally early.
- Reels (#192): of the 623 dev clips in gold games, 329 (52.8%) hold their whole gold rally and
  end before the next gold serve, with the 1 s and 1.5 s pads. Of the same 623, 139 (22.3%) end
  before the gold rally ends, by a median 1.4 s more than the pad, and 4 of those also start
  after the gold serve. 83 (13.3%) cut a run rally that overlaps no gold rally, such as play
  between rallies. 56 (9.0%) start after the gold serve, and 16 (2.6%) cut a run rally that joins
  two gold rallies. Longer pads alone reach 70% at 2 s and 3.5 s, so the 95% reel gate needs
  better rally ends and fewer extra rallies, not padding.
- Events stage (#214): until #214 the events stage moved some of these ends earlier. On the same
  player and ball files, keeping them took matched rallies on dev from 61 to 79 of 853 (9.3%)
  and clips with the whole rally from 358 of 657 (54.5%) to 423 of 583 (72.6%).
- False serves (#223): see K6.
- Ball at rest (#223): the v7 tracker follows the ball after the rally is over, so many rallies ran
  to the next formation. A rally now also ends 0.6 s after the ball comes to rest (DESIGN 6.6 step
  9). On the 14 dev cameras that aren't held out, the median dead time in a clip went from 7.4 s to
  4.3 s. Dead time is the time in a clip before the gold serve and after the gold end. Clips with
  the whole rally went from 0.955 (95% interval 0.919 to 0.987, n=382) to 0.968 (0.924 to 0.998,
  n=439): 0.926 to 0.937 on low down-the-line cameras, 0.953 to 0.977 on high ones and 0.991 to
  0.992 on diagonal ones. Rallies with start and end both within 0.5 s went from 8.3% to 15.3% of
  636. What it costs: 25% of the rallies end more than 0.5 s early, against 14% before. If each
  rally were cut as a clip, 92.8% would reach the gold end, against 95.9%. Reels lose less because
  they pick long rallies.
- Final check of the rest rule (#223). Before is the code with the false-serve rule only:

  | Cameras | Clips with the whole rally | Rallies ending over 0.5 s early | Median dead time |
  |---|---|---|---|
  | 5 held-out dev cameras, all high | 95 of 102 (93.1%) to 106 of 118 (89.8%) | 44 (22.6%) to 71 (36.4%) of 195 | 6.0 to 3.5 s |
  | All 19 dev cameras | 460 of 484 (95.0%) to 531 of 557 (95.3%) | 116 (16.4%) to 197 (27.8%) of 708 | 7.0 to 4.1 s |
  | 3 new low games (#242), not in the dev rows | 56 of 80 (70.0%) to 70 of 88 (79.5%) | 23 (21.5%) to 26 (24.3%) of 107 | 5.7 to 3.2 s |

  After it, the 95% intervals are 81.9% to 99.0% on the held-out cameras, 91.5% to 98.6% on all of
  dev and 71.9% to 84.4% on the new games. The held-out share fell from 93.1% to 89.8%, within its
  interval. Dev is just above the reel gate's 95% in total, and the gate itself is read on test. On
  dev, low cameras are at 133 of 142 (93.7%), high ones at 275 of 291 (94.5%) and diagonal ones at
  123 of 124 (99.2%). Low cameras that nothing was tuned on are well below it. With the 3 new games
  in dev, the total would be 601 of 645 (93.2%). Rallies with both ends within 0.5 s went from 10.2%
  to 15.9% of 853 on dev.
- Skipping doubtful clips (#223) was tried and left out. 76 signs of a bad clip were tried, and a
  clip with the sign was swapped for the player's next best rally. With the sign picked with each of
  the 14 cameras left out in turn, 420 of 434 clips were whole (96.8%), against 425 of 439 (96.8%)
  without skipping.
- Weak spots of the rest rule (#223), not fixed: a ball that the tracker loses for 1.0 to 1.5 s can
  look like a ball at rest and end a live rally. On the same 14 cameras, rests with over 1 s unseen
  ended a rally more than 0.5 s early 10 of 52 times, against 38 of 183 for rests with under 0.5 s
  unseen. Allowing at most 1 s unseen kept the same 96.8% of clips whole, and at most 0.75 s kept
  95.0%. A ball that the server holds still can also end a rally before the hit, when the rally
  starts about 2 s or more too early. Asking that the ball moves first kept 96.4%.
- Waiting for the ball to cross the net again (#258) was tried and left out. The idea was that a
  rest doesn't end the rally when the ball crosses the net soon after it. A crossing is a ball seen
  above the net's tape in the picture and also some way below it, within 1.5 s, in either order. The
  settings were 1 or 2 crossings, 2, 3, 4 or 5 s after the rest starts, and 0.03 or 0.06 picture
  heights below the tape, so 16 variants. They were scored on 17 tuning cameras: the 14 above and
  the 3 low ones of #242, which count as tuning cameras from now on.
- The aim of #258 was at most 20% of rallies ending over 0.5 s early, a median dead time of at most
  4.8 s and no lower share of whole clips. Each camera was left out in turn, and the other 16 picked
  the variant with the fewest early ends within the dead-time and whole-clip limits. 16 of 17 picks
  were the rule as it is. The other pick, 2 crossings in 2 s for one low camera, lost 3 whole clips
  there and left its number of early ends the same. The fewest early ends of any variant were 127
  (20.5%), with 6.0 s of dead time. The last column is the variant with the fewest early ends at 4.8
  s or less, 1 crossing in 2 s and 0.06 picture heights. It was chosen by hand on all 17 cameras,
  and its share of whole clips is too low. The 620 are the rallies that overlap exactly one gold
  rally:

  | 17 tuning cameras | Rule as it is | Left-out picks | 1 crossing in 2 s |
  |---|---|---|---|
  | Rallies ending over 0.5 s early | 152 of 620 (24.5%) | 152 (24.5%) | 139 (22.4%) |
  | Rallies ending over 1.0 s early | 88 (14.2%) | 88 (14.2%) | 78 (12.6%) |
  | Median dead time in a clip | 4.1 s | 4.1 s | 4.5 s |
  | Clips with the whole rally | 495 of 527 (93.9%) | 492 of 527 (93.4%) | 482 of 518 (93.1%) |
  | The same on low cameras | 203 of 230 (88.3%) | 200 of 230 (87.0%) | 193 of 224 (86.2%) |

- Why crossings don't help (#258). First, a rest causes only 72 of the 152 early ends. A ball gap or
  the next formation causes the other 80. Second, in 37 of those 72 the ball doesn't cross the net
  between the rest and the gold end. Third, the ball crosses the net again within 3 s of the end in
  31% of 775 gold rallies, so waiting for a crossing adds dead time. With no rest rule at all, 95 of
  620 (15.3%) would still end early: the 80, and 15 of the 72, which then end early for another
  reason.
- Events after the rally's end (#258): the events stage looks only up to the end, so it can't find
  them. On the 3 tuning games with full-event gold, which aren't the 3 low games of #242, 17 of 385
  gold hits and 30 of 288 gold bounces come after it, in 21 of 95 rallies. 17 more gold rallies
  weren't counted, because they overlap no run rally or several.
- Timing on the corrected labels (#304): the counts of early ends above were measured on late labels
  (K20), which made ends look earlier than they are. On corrected labels, of the 676 gold rallies on
  the 17 tuning cameras whose serve is found, 91 (13.5%) end over 0.5 s early and 339 (50.1%) over
  0.5 s late. `BALL_GAP_S`, `REST_S` and `REST_LAG_S` were tried again and kept their values. A rest
  of 1.6 s with a lag of 0.2 s would put 291 of 775 ends within 0.5 s instead of 246, but it cuts
  whole clips from 92.8% to 90.1%. With the new `HIT_LEAD_S`, both ends are within 0.5 s for 171 of
  775 rallies (22.1%), up from 143 (18.5%).
- Two fixes for reels on low cameras (#257) were tried and left out. On the 10 low tuning games and
  the corrected labels, 203 of 231 clips (87.9%) hold the whole rally. The 28 others come from 11
  rallies. The rest rule causes 10 of them, a false serve formation that cuts the rally 6, the ball
  gap 5, a missed next serve that joins two rallies 4, and a clip that starts too late 3. Settings
  were picked with each of the 17 cameras left out in turn, and reels were picked again each time.
- Going on after a ball gap (#311): a gap over 1.5 s didn't end the rally when the ball was seen
  again within 2 to 3 s and then crossed the net within 0.5 to 2 s, 20 settings in all. On all 17
  cameras the best one, 2.25 s and 1.5 s, saves both rallies that the gap cut. Left out, the pick
  changes with the camera and low cameras lose.
- Longer clips after a rest (#312): a clip whose rally the rest rule ended ran 0.25 to 1.5 s longer.
  On all 17 cameras the best setting, 1.25 s, leaves no low clip that a rest cuts short. But longer
  clips fill the 90 s of a reel sooner, so whole clips drop out and others come in. Left out, low and
  high cameras lose.

  | 17 tuning cameras | Today | Ball gap, left out | Longer clips, left out |
  |---|---|---|---|
  | Clips with the whole rally, low | 203 of 231 (87.9%) | 197 of 230 (85.7%) | 190 of 217 (87.6%) |
  | The same, high | 171 of 175 (97.7%) | 171 of 175 (97.7%) | 163 of 170 (95.9%) |
  | The same, diagonal | 122 of 123 (99.2%) | 119 of 120 (99.2%) | 111 of 112 (99.1%) |
  | The same, all | 496 of 529 (93.8%) | 487 of 525 (92.8%) | 464 of 499 (93.0%) |

  | Today to left out | Low | High | Diagonal | All |
  |---|---|---|---|---|
  | Ball gap (#311): rallies ending over 0.5 s early | 50 to 46 of 315 | 29 to 28 of 245 | 12 to 10 of 115 | 91 to 84 of 675 |
  | Ball gap: settled winners right, no change | 174 of 267 | 146 of 188 | 71 of 93 | 391 of 548 |
  | Ball gap: median dead time in a clip | 4.4 to 4.6 s | 4.6 to 4.7 s | 4.5 to 4.8 s | 4.5 to 4.7 s |
  | Longer clips (#312): median dead time in a clip | 4.4 to 5.3 s | 4.6 to 4.9 s | 4.5 to 5.4 s | 4.5 to 5.3 s |
  | Longer clips: mean clips in a reel | 6.7 to 6.5 | 6.3 to 6.1 | 6.2 to 5.6 | 6.5 to 6.2 |
  | Longer clips: mean seconds in a reel | 81.5 to 82.1 | 86.8 to 87.6 | 85.0 to 84.6 | 83.8 to 84.2 |

- A check made after seeing that result (#312): with today's clips kept and only made longer, low
  cameras reach 208 of 231 (90.0%) left out and the other setups stay the same. The median dead time
  is then 5.6 s and the longest reel 97.4 s, over the 90 s of DESIGN 3.3. The 5 clips gained come
  from 2 games.
- On test (#224), 78.4% of 916 clips hold the whole rally (95% interval 69.4% to 86.2%): 81.6% on low
  cameras, 70.1% on high ones and 81.9% on diagonal ones. Each setup's whole interval is below 95%.
  Serves within 3 s of gold are also rarer than on dev, 73.8% against 82.4% (K6).

## K9 · The lens model can't fit one camera

- Where: `src/dinkdata/court/solver.py` and the lens fields of `camera.json`
- What: the solver fits one focal length, k1 and k2, with the principal point at the image
  centre. On `c_20e72e442116f3ef` (dtl_high, train, one game) the fitted lines miss the near
  baseline. The review error is 8.15 px against the 6.0 px limit, and the near corners are 29
  to 31 px off when held back. Claude's draft and Robby's hand clicks fail in the same place, so
  new clicks won't fix it. In a one-off test, freeing the lens centre, k3 and lens tilt cut the
  mean keypoint error from 4.14 to 0.78 px, so the lens is probably tilted.
- Fix: none yet. The camera is left out of #50. Its v1 is in R2 but isn't approved, so don't use
  it for tuning or training. A richer lens model changes `camera.json`, a contract change that
  needs both owners. Consider it if more cameras fail this way.

## K10 · Counts ship as 0 when the game log has no events

- Where: `src/dinkdata/stats/compute.py`, `judge_error`, `judge_winner` and `_confidence`, which follow
  "Confidence and shipping" in `docs/STATS.md`
- What: an error count collects only rallies that ended `net` or `out`. A rally whose
  `end_reason` is `null` adds no item, counted or left out. A stat with no items takes the mean
  `conf` of the game's rallies, so it ships as 0. Until the events stage (#156) is built, every
  `end_reason` is `null`, and any game whose rallies average 0.5 `conf` or more tells all 4
  players they made 0 net errors, 0 out errors and 0 serve faults. Once events exist, rallies
  that still end `null` or `unexplained` lower these counts without lowering their confidence.
- Winners: a rally with no hits adds a left-out item only for the team that won it. So a player
  whose team won no recorded rally, or a game with no known winners, ships winners as 0. When
  one team won every recorded rally, its players' winners don't ship and the other team's ship
  as 0, which reveals the winner. ADR 0019 doesn't allow that.
- Fixed: a rally with no hits is left out of the three error counts and winners for all 4
  players, with the reason `events_missing`. A rally with hits and an unknown end is left out of
  the three error counts for all 4 players, with the reason `end_unknown`. Those four counts
  lose confidence by the share of the game's rallies left out. A count ships for no one in a game
  with more than 15% of its rallies left out of that count.
- What is left: the 15% is provisional, and real games set it. In made-up games with 15% left
  out, 93% of net error counts are off by at most 1 in games of 40 rallies, and 85% in games of
  60, because a longer game misses more errors.

## K11 · Counts by unknown hitters show who won in stats.json

- Where: `src/dinkdata/stats/compute.py`, `judge_error` and `judge_winner`
- What: when the hitter of a rally's last shot is unknown, an error is left out for the losing
  team only and a winner for the winning team only. With more than 15% of rallies left out of a
  count, that count ships for no one. Below that, unknown hitters can still stop one team's count
  and not the other's, in a game whose rallies have a `conf` just over 0.5.
- Players don't see it. The report hides a count from all 4 players of a game when any of them
  has one that didn't ship because rallies were left out (`_held_back` in
  `src/dinkdata/report/build.py`). `stats.json` stays internal and still has the gap.
- Limit of that guard: it covers the three counts and the out-error marks, not the rest of the
  landing map. An out error by an unknown hitter is left out of the map for the losing team only,
  so a map that ships for one team and not the other can still show which team won. #215 takes
  the serves off the map of a team that gets no serve stats. That map has fewer bounces, so a few
  such out errors are enough to stop it.
- Fix: none yet. Leaving these rallies out for all 4 players would fix it. That changes a stat
  definition, so both owners decide.

## K12 · The report's rounded percentages can still narrow down a player's serves

- Where: `_row` and `_share` in `src/dinkdata/report/build.py`
- What: partners' serves add up to about the rallies their team served. Only the serving team
  scores, so a low total can show which team lost, which ADR 0019 doesn't allow. The report shows
  no count of serves or returns, shades the landing map by share and leaves serve faults out. But
  a share of a few shots narrows down how many there were. Returns work the same way.
- Size: the report rounds shares to the nearest 10% for this reason (#175). We counted every
  possible result with 6 to 15 serves, for a reader who knows nobody hits more than 20. With the
  table and the map's shading, 1.7% of results leave one possible total, and the median result
  leaves 8. With whole percentages, 63% left one. 87% in with 54% deep, 31% medium and 15% short
  could only be 13 of 15.
- Fix: none planned. Marti accepted this leak in a review of #175 while reports aren't sent
  to players (https://github.com/roberto-cantero/dink-data/pull/175#pullrequestreview-6342068398).
  Coarser steps or a minimum number of shots would hide more. `stats.json`
  keeps the exact values.

## K13 · The landing map can mark more out errors than the count shows

- Where: `judge_error` and `_landing_map` in `src/dinkdata/stats/compute.py`
- What: an unreviewed close call is left out of the out error count, but its bounce stays in the
  landing map's out errors. If the count still ships, the report can say 1 out error and mark 2,
  one of them for a ball that may have been in. It doesn't show who won, because the marks are the
  player's own shots. It can't happen until #156 adds bounces to the game log.
- Fix: fixed in #175 for #157. `_landing_map` leaves the out error of an unreviewed close call off
  the map, as `judge_error` leaves it out of the count, and a unit test checks it.
  `docs/STATS.md` now says the close-call rule covers the map's out errors.

## K14 · The ball tracker misses the ball at many hits, and can take a head for the ball

- Where: the network, and the linking in `src/dinkdata/ball/paths.py`
- What: the rule-based tracker lost a ball that touched a player in the picture, so it missed most
  hits. #222 replaced it with the trained tracker, which sees a ball in front of a player but still
  misses some near hits.
  The linking picks the peaks that move like a ball, so a moving head can win when no ball is in
  flight. These heads can still be picked. Each was tried in made-up clips on the three synthetic
  cameras, with a head that scores 0.8:
  - A far head that crosses the picture at 2.5 ft/s or more almost always becomes the ball. That is
    slower than a walk. From the high camera 2 ft/s is enough. At 1.25 ft/s or less it never does.
    A head that scores 0.4 needs 3 ft/s.
  - On a low camera a near head is seen over our net too, and 0.6 ft/s is enough.
  - A still head whose peak jumps between the network's pixels, if it stays less than about 3 s, or
    shows in only about half to three quarters of the frames.
  - A head first seen as the ball arrives, for up to 2 s after the ball is gone.
  - Sometimes a person who takes the dead ball and stays there, for up to 2 s.
  Soft dinks that repeat from almost the same place, along the camera's line, look still and can be
  dropped. Tests for four of these cases are marked as expected failures.
  A ball on a court behind ours is kept, because the picture doesn't give its depth. Overlay masks
  also cover logos painted on the floor of some courts, so a ball crossing one is lost there and only
  a short gap is filled.
- Fix: the trained tracker (DESIGN 6.5) finds the ball in front of a player more often. Its first
  version (#219) finds 77% of the balls on 36 of the 38 dev clips, against 60%. With its peaks
  linked (#220) it finds 73%, and 88% of what it reports is right, against 82%. Linking leaves out
  peaks that stand still. A ball is followed for up to 2 s after a flight, but one that lies still
  for longer, or is held before a serve, is still missed. With the ball followed after a flight, the
  version trained on all 67 clips (v3, #221) finds 85% on all 38 dev clips, against 58%. Within 5
  frames of the 11 hits that event gold marks in these clips it finds 83 of 111 balls, against 57
  for the rules. The pretrained versions (#203) find 95 (v7) and 99 (v9), against 83 (v3) and 88
  (v5) with the same seeds. Near 34 sharp turns inside rallies they find 334 and 330 of 364, against
  305 and 309. So hits are better but not fixed: at 4 of the 11 v7 still misses more than a fifth of
  the balls. Masking only what is drawn over the video, and not the floor, would fix the logos.

## K15 · Test eval scores the agreement game against hand labels

- Where: `src/dinkdata/eval/load.py`, the labeller choice in `_Reader.gold`
- What: with two labellers on a video, eval takes the first handle in alphabetical order. The
  agreement game `v_642722c65f9a99e5` has Marti's hand labels and Robby's reviewed Claude draft,
  so `dink eval --split test` scores the pipeline on it against Marti's labels. Every other
  full-event game uses reviewed drafts. `--gold-labeller robby` applies to every kind of gold, so
  it also drops the rally-level gold that only Marti labelled. Eval's notes name the labeller it
  used, but a gate result can hide that.
  The reconciled files, Marti v15 and Robby v3, match on every event within 2 frames, so today
  the gap affects bounce positions, about 0.7 ft apart, and about 3% of in or out calls. One
  rally end also differs by 26 frames, which can fall outside the 0.5 s rally match, so the
  rally rows for this game can depend on the labeller too.
- Fix: fixed in #199. Each kind of gold has a gold owner, whose version counts when a video has two
  labellers (`docs/EVAL.md`). Robby owns full-event gold and ball clicks, and Marti owns
  rally-level gold. So test eval scores this game's events against Robby's reviewed version and
  keeps Marti's rally-level gold. Foot and named foot clicks have no owner and still take the
  first handle in alphabetical order. `--gold-labeller <kind>=<handle>` picks one kind.

## K16 · The decoder leaves many end reasons null

- Where: `src/dinkdata/events/viterbi.py`
- What: the decoder writes an end reason only when the ball shows it: a net touch, a bounce on the
  hitter's half, an out bounce or a second bounce. All but the net touch need a camera. A ball lost
  after the last hit leaves it null, and so does a reason that is less than 60% likely. It never
  writes `fault` or `unexplained`. On 3 dev games it gives a reason for 44% of the matched rallies and
  is right for 75% of those. The greedy decoder, deleted in #326, gave one for 61% and was right for
  45%. Rallies that end null are left out of the error counts for all 4 players, and past 15% of a
  game's rallies a count ships for no one (K10).
- Walls: a last touch on a wall or out of view also leaves it null. A rule that reads the ball's
  flight is built and is off until both owners have seen the dev read of #355 (#352). On the 10
  silver games with every event right, it takes the right end reasons from 104 to 115 of 140, with 2
  wrong. With the spotter's events and the silver rally times it adds 2, because the spotter finds
  only 15 of the 34 last touches without a click. A wall touch whose pixel does map to the floor
  still gets a floor point, and the rule doesn't look at those. Its limit on how badly the
  detections may fit one flight (`WORST_FIT`) decided nothing on those games or on made-up tracks.
  Detections that fit no flight pull the fitted one to the camera, where another check refuses it
  first.
- What is fixed: this entry was first about the rule spotter. When a ball bounced just in front of a
  player, along the camera's line of sight, it passed the player's wrist in the picture, and the
  rules read the bounce as a hit. The trained spotter reads where the ball would be on the floor
  too. On 3 dev games, inside the labelled rally times, the rules found hits with a precision of
  0.424 and a recall of 0.733, and the trained spotter with 0.884 and 0.829 (#283). The rules are
  deleted (#284).
- Fix: better rally times and a better spotter would show more rally ends. A 3D check could also
  help: a bounce's kick fits a floor contact at the bounce's floor point, with the speed along the
  floor kept and the speed up reversed.

Three more limits of the spotter and the decoder, to follow up after #156:

- Without players.parquet the trained spotter misses the serve on the synthetic rallies, so the
  decoder puts one at the rally's start with a `conf` of 0.1.
- A drop serve bounces near the server's wrist before the serve. That bounce may be taken as the
  serve and the real serve as the return. No test covers it.
- An event's `conf` comes from the spotter's probability, not from a measured share of events that
  are right. So an error count that is wrong can pass 0.5 and ship. With the rule spotter and the
  greedy decoder no stat shipped on two dev games, because more than 15% of rallies were left out of
  each count (K10). Before that limit, 8 and 10 of 36 shipped with wrong counts.

## K17 · The nightly backup fails on unchanged files

- Where: `.github/workflows/backup.yml`, and `put_if` in `src/dinkdata/data/r2.py`
- What: `put_if` uploads through boto3, which stores no modified time. rclone then falls back to
  each bucket's own upload date, which is always later in the backup. With `--immutable` alone,
  every such file failed from the night after it was first copied. The first 10 failed on
  6 December 2026, and the count grew to 353 by 16 December. All had matching size and hash. New
  files were still copied. The errors also printed file paths in the public log.
  Of the 353, 334 were calibration files, which `studio/calibrate.py` saves. The other 19 were
  Robby's reviewed `gold-events` labels, filed by a local script that also calls `put_if`. The
  studio uploads its saves through rclone, which stores the modified time, so those files never
  failed.
- Fix: fixed in #243. The copy compares size and hash with `--checksum`, a second step checks
  that no backed-up file is missing or changed, and the log cuts out the paths.

## K18 · Gold serve times are often late

- Where: the rally gold in `labels/gold-rallies/`
- What: in 48 serves from 6 dev games, the gold start is a median 0.48 s after the paddle hits the
  ball, and 23 of the 48 are more than 0.5 s off (#224). The median delay runs from 0.11 to 0.88 s
  by game, and diagonal cameras have the longest. So a serve the run times right can count as
  missed in the rally rows and in `serves_found_within_0_5s`.
- Fix: since #254 the rows that judge a rally's server or winner pair by serve time within 3 s, so
  late gold no longer takes rallies out of them. Both owners agreed on #224 to leave the gold times
  as they are, so the 0.5 s rows still have the problem.
- Cause: mostly the studio's clock (K20), found after #224 was settled. In 5 of the 6 games, 23 of
  40 serves are more than 0.5 s off, and none are once the video's start is taken off. The sixth
  game is on a held-out camera, so it wasn't opened.
- What is left: the tuning games and the test games are right since 28 December 2026. The held-out
  dev games aren't corrected (K20).

## K19 · A gold rally can reopen as reviewed without a winner

- Where: `_from_saved` in `src/dinkdata/studio/events.py`
- What: a saved file keeps only `reviewed`, so on reopening the studio counts a start, end or
  winner that differs from rally gold as settled. Move a rally's start and end, set its end
  reason, delete its winner and save. The file rightly says the rally isn't reviewed. Reopen it,
  and the missing winner counts as settled, so the rally shows as reviewed and the next save
  writes that. The page does warn that the winner differs from rally gold. Found in the review of
  #275, which leaves gold as it was.
- Silver had the same problem with the start and end. Set a rally's end reason, accept neither its
  start nor its end, and save. A newer draft that moves both made them count as settled.
- Fix: fixed in #332 for #290. A missing winner counts as settled only when the file says the rally
  is reviewed. In silver, a start or end that any of Claude's drafts has doesn't count as the
  labeller's change. If the labeller moves a start or end to the exact frame of another draft and
  saves before the rally is reviewed, they have to accept it again.

## K20 · The studio's rally labels are late by the time of the first picture

- Where: `now()` in `src/dinkdata/studio/static/rally.js`, and every other read or seek of
  `video.currentTime` in the studio's pages and in `src/dinkdata/highlights/player.py`
- What: a browser counts `currentTime` from the file's own zero, and the contract counts `t` from the
  first frame. A PickleCam recording's first frame can come later than that zero, and `dink ingest`
  keeps the gap, because it copies the stream. Rally mode saved `currentTime` as `t`, so every
  start, end and game time in a label file is late by the same amount.
- How much: 21 of the 22 tuning games start late, by a median 0.48 s and at most 1.03 s. 14 are over
  0.25 s and 10 over 0.5 s. Three of these games also have event gold, which uses exact frames, and
  their rally labels start 0.09, 0.35 and 0.48 s after it. Their first frames come at 0.10, 0.30
  and 0.50 s. The held-out dev cameras and the test games weren't opened, but labels made in the
  same page would be late in the same way.
- Not affected: marks made on a paused frame in events mode, foot clicks, runs and rendered reels.
  They all use frame timestamps. In events mode, only R, S or D pressed while playing saved a
  late frame.
- What it does to the scores: with each game's first timestamp taken off its gold, rallies that end
  more than 0.5 s early on the 775 tuning rallies go from 24.0% to 12.8%. Serves found within 0.5 s
  stay at 45.9%, but go from 42.4% to 62.4% on diagonal cameras and from 48.3% to 41.7% on high
  ones. Serves found within 3 s and winner accuracy move by 0.3 points or less. The timing constants
  were tuned on late gold. #304 tried them again on the corrected tuning gold and changed one,
  `HIT_LEAD_S` (K6, K8).
- Fix: the session now sends the video's first timestamp, and the pages read and set the time through
  `VideoClock` (`static/clock.js`), which adds or subtracts it. The reel page does the same.
- Corrected on 28 December 2026 (#224): 21 of the 22 tuning games and 21 of the 24 test games marked
  by hand have a new version with the first timestamp taken off. The other 3 of those test games
  start at 0. The old versions are kept.
- Set again on 28 December 2026 (#302): the 13 test games that started from Claude's drafts failed
  the agreed check, so Marti set every time in them again in the fixed studio (`docs/EVAL.md`,
  Gates). The old versions are kept.
- What is left: the 5 held-out dev cameras aren't corrected yet. The fixed studio shows late marks
  late by the first timestamp. Don't edit such a file by hand before it is corrected, because one
  version would then mix both clocks. Rally mode warns about this when it opens a saved file of a
  video that starts late. A label file doesn't say which clock made it, so list the files to correct
  before anyone labels with the fixed studio. The note on time at the top of
  `src/dinkdata/contracts/common.py` still says that `t` and `currentTime` are the same number, and
  changing it needs both owners.

## K21 · The trained spotter can find a hit just before the serve

- Where: `src/dinkdata/events/train.py`, `_mark`
- What: a labelled rally starts at the serve, and training takes no frame outside a rally as "nothing"
  (#276). So nothing teaches the frames just before a serve, and a run's rally often starts earlier.
  On 24 made-up rallies that start 10 frames early, a spotter of the ball's motion alone found a
  false hit before every serve. With all the inputs of #282 it found none. Trained on
  poorer rallies, where only two players hit, it still found one 5 frames before a serve. A server
  who holds the ball has a wrist beside it, so real games could be worse. The decoder may take
  that false hit as the serve.
- Fix: fixed in #291. Robby decided that the 10 frames before a labelled serve teach "nothing", which
  changes a rule of #276. It removed all 24 on the made-up rallies. The bounce of a drop serve can be
  among those frames, and finding it would be wrong too, because it isn't an event of the rally.
  `dink events compare` counts what is found in those 10 frames as false. Real games will show
  whether 10 is enough, because a server can hold the ball for longer.

## K22 · A serve or return that failed doesn't always count as not in

- Where: `_judge_landing`, `judge_serve` and `judge_return` in `src/dinkdata/stats/compute.py`
- What: a serve or return that hits a wall, fence or ledge before the floor ends the rally `out` or
  `unreturned` with an X, which has no `court_xy`. `_judge_landing` reads that X as a bounce the
  camera couldn't see and leaves the shot out, so the percentage comes out too high. The same
  happens when the bounce of an `out` shot is out of view. Only the `net` end reason makes a serve
  or return count as not in.
- What else: a serve that lands on the server's own side ends the rally `unreturned`. The code takes
  every serve bounce to be on the receivers' half, so it can count that serve as in. The out error
  and serve fault counts are right in every case.
- Fix: the shots with no `court_xy` are fixed for #278. `_failed` counts the rally's last serve or
  return as not in after `net`, and after `out` or `unreturned` when its bounce has no `court_xy`.
  Robby decided the wall case on 28 December 2026.
- What is left: a serve that landed on the server's own side can still count as in, and so can a
  return on the returner's own side after a serve whose bounce wasn't seen. Trusting `unreturned`
  would fix both for labels, where neither happens on dev. The greedy decoder, deleted in #326, gave
  that end reason far too often, so with it on 27 dev games the run's serves in would have gone from
  25 of 59 to 17 of 77. This wasn't measured with the Viterbi decoder.
  On the 4 with event gold, 117 of 140 were in. Fix it once end reasons can be trusted.

## K23 · The pose model runs on the CPU on GPU pods

- Where: `RTMPose._load` in `src/dinkdata/players/models.py`, and `onnxruntime` in `pyproject.toml`
- What: the code asks for `CUDAExecutionProvider`, but the project installs the CPU build of
  onnxruntime. On a pod it offers only `AzureExecutionProvider` and `CPUExecutionProvider`, so the
  pose model runs on the CPU without a warning, and the GPU is idle most of the time. `run.json` still
  records the whole players stage as `cuda`, so the GPU time rows of `dink eval` count this time.
- What else, until #300: onnxruntime picked its thread count from the host's cores, not the pod's
  share. On an RTX A4000 pod with 6.8 cores on an 80-core host, one picture of 6 people took about
  330 ms, and about 110 ms with 7 threads (#277, commit `69f20d2`).
- How slow: a camera with 10 to 17 people near the court took about 0.3 s a picture or more, against
  about 0.15 s with 4 people. The players stage of that 22-minute recording took 72 minutes with 8
  threads. Check that a long, crowded game fits in the pod's 4-hour timer.
- Fix: the thread count is fixed in #300. `cpu_limit` reads the container's CPU limit from its cgroup
  files, and `RTMPose._load` starts that many threads, rounded up. Without a limit, as on a Mac,
  onnxruntime still chooses. `OMP_NUM_THREADS` and `taskset` didn't help. The speed on a pod wasn't
  measured with this code, only with launchers outside the repo that set the same option. The next
  GPU run should measure it.
- Same keypoints: on 60 made-up pictures on a Mac, 3 to 8 and 16 threads gave exactly the default's
  keypoints. With 1 or 2 threads the positions were the same, and about 4% of the scores moved by
  about 0.000001 at most. Real pictures weren't compared.
- What is left: the pose model still runs on the CPU, because the GPU build of onnxruntime is a new
  dependency that both owners must agree on. `run.json` still says `cuda` for the whole players stage.

## K24 · The run can name the server's partner as the server

- Where: `split_server` in `src/dinkdata/players/serve_check.py`
- What: it takes the serving partner who stands farther out on the serving side. A team that stacks
  has both partners on that side, and the one farther out can be the partner. On the high game of
  the silver set, 5 of the 12 servers the run named in the 14 labelled rallies are wrong, with a
  `conf` from 0.72 to 1.0. In each of the 5 the team is right and the partners are swapped. The
  other three silver games have none wrong in 30.
- What it touches: serve stats by player. It also swapped two players in the first real table of
  #282, because training matched names by who serves. Training now matches the hitter of each hit
  by the wrist nearest the ball (#283), so it no longer reads the servers.
- Fix: none yet. The wrist nearest the ball at the serve named all 5 right.

## K25 · A corrected rally gold can make an unfinished gold rally reopen as reviewed

- Where: `merge` and `_from_saved` in `src/dinkdata/studio/events.py`
- What: events mode compares a saved gold rally only with the latest rally gold. So a start, end or
  winner the labeller never settled counts as settled once a newer rally gold changes it. Settle a
  rally's start and end, set its end reason, leave its winner and save. The file rightly says the
  rally isn't reviewed. Correct the winner in rally mode and reopen. The rally shows as reviewed,
  and the next save writes that with the old winner. The page warns that the winner differs from
  rally gold. It gives no warning when the newer rally gold moved only the start or end.
- What else: a reviewed replay that rally gold later stops calling a replay reopens as reviewed with
  no winner. Both were reproduced on made-up data in the review of #332.
- Fix: fixed in #336 for #335. The studio now compares with every version of the rally gold that
  loads. In a rally that isn't reviewed, a start, end or winner that any version had for that rally
  doesn't count as the labeller's change. A replay that stops being one needs its winner accepted.
  If the labeller changes a value to one that another version has and saves before the rally is
  reviewed, they have to accept it again.
- What is left: the file doesn't say whose rally gold it was built on. So a saved file reopened on
  another labeller's rally gold, with `--rallies-from`, is compared only with that labeller's. And a
  rally the labeller moved more than 2 s away from an old version isn't compared with that version.

## K26 · Far players are placed too far away

- Where: `extract.py` in `src/dinkdata/players/`, which maps the foot point to `foot_court`
- What: the foot point is the midpoint of the ankles, about 0.3 ft above the floor. The floor
  mapping treats it as a floor point, so it lands past the player, away from the camera. The lower
  the camera and the farther the player, the bigger the error. On 9 dev games, 101 of 822 markers
  were more than 3 ft from the named foot click for this reason or a wrong foot point, and 100 of
  the 101 were on the far half.
- What it touches: everything that reads `foot_court`, such as the serve formations. The effect
  there isn't measured.
- Fix: the reel marker moves down to the floor since #297 (`_below_ankles` in
  `src/dinkdata/highlights/markers.py`), which puts 93 of the 101 right. Doing the same for
  `foot_court` needs its own PR and the full `dink eval` table.

## K27 · Two partners can have each other's name for a while

- Where: `_by_track` in `src/dinkdata/players/naming.py`, which gives a whole track one name
- What: when partners cross, or one leaves the picture, ByteTrack can go on with the other person.
  The whole track kept one name, so the names were swapped until it jumped back, up to 31 s later. And
  when partners dress alike, a good track could take the wrong name. On 9 dev games, 14 of 822
  markers were on the partner's place for one of these reasons. At 893 gold serves of the 28 tuning
  games, the name of the player on the server's place didn't fit the gold server at 50.
- Fix: `pair_names.py` names the two partners together over the whole recording (#297). 10 of the 14
  markers are right now, and 26 of the 893 serves don't fit. At 18 of the 26 the clothes agree
  with the run, so the label or the players' places may be off there. That is weak evidence,
  because the fix reads the same colours.
- What is left: the 4 other markers are in one low game, where both near players wear black shirts.
  The colour feature hardly tells them apart, though their shorts differ to the eye.

## Entry format

```
## K1 · Short title

- Where: file and line
- What: what goes wrong, and when
- Fix: the fix, or the plan for it
```
