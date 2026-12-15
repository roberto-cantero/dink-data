# Known issues

Bugs and design mistakes found in DinkData's code. Check this file before working in an area,
and add an entry when you find a new one. When an issue is fixed, set its status to Fixed and
link the PR. Don't delete entries.

The prototype's problems are summarised in ADR 0001.

| ID | Area | Problem | Severity | Status |
|---|---|---|---|---|
| K1 | CI | The gitleaks pre-commit hook scans only staged changes, so in CI it checks nothing | Medium | Open |
| K2 | Video | On macOS, OpenCV and PyAV each bundle FFmpeg, and importing both prints duplicate-class warnings | Low | Open |
| K3 | Data | Two people running `dink ingest` at the same time can lose catalog and id-map rows | Medium | Fixed (#86) |
| K4 | Studio | One labeller saving on two Macs while R2 is down can leave a version that never uploads | Low | Open |
| K5 | Court | About 1 in 20 low down-the-line fits with points on every court line takes 5 to 10 s | Low | Open |
| K6 | Players | After tuning on dev, the serve detector puts 70% of gold serves within 3 s but only 29% within 0.5 s | High | Open |
| K7 | Players | A missed first serve can leave the two partners of a team swapped | High | Open |
| K8 | Players | Serve-rule rally ends run about 20 s past the gold end, so no rally passes the eval's 0.5 s match | Medium | Open |
| K9 | Court | The lens model can't fit one camera, so its near baseline is off by up to about 30 px | Low | Open |
| K14 | Ball | The rule-based tracker misses the ball at most hits | High | Open |
| K15 | Eval | Test eval scores the agreement game against Marti's hand labels, not Robby's reviewed version | Medium | Open |
| K16 | Events | The rule decoder reads a bounce just in front of a player as a hit, and leaves most end reasons null | High | Open |

## K1 · Gitleaks doesn't scan in CI

- Where: `.pre-commit-config.yaml` and `.github/workflows/ci.yml`
- What: the gitleaks hook checks staged changes. CI runs pre-commit with `--all-files`, where
  nothing is staged, so secrets in a PR would only be caught on the author's machine.
- Fix: add a CI step that runs `gitleaks git` over the PR's commits.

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

## K8 · Serve-rule rally ends are about 20 s late

- Where: `src/dinkdata/players/rallies.py`, `rally_end` without `ball.parquet`
- What: without a ball track a rally runs to the next serve formation, which starts about 20 s
  after the gold end on the dev run. The eval pairs a rally only when its start and end are both
  within 0.5 s, so 1 of 44 pairs, and every row over paired rallies (serve states, winners,
  partner identity, clips with the whole rally) is scored on that one rally.
- Fix: the ball-gap end (DESIGN 6.6 step 9) once the ball stage writes `ball.parquet`.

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

## K14 · The rule-based ball tracker misses the ball at most hits

- Where: `src/dinkdata/ball/blobs.py`, `find_blobs`, and `src/dinkdata/ball/tracklets.py`
- What: a ball that touches a player in the picture joins the player's blob and is lost. On 6
  train games, two flights less than 1 s apart have at least one frame with no sure ball
  between them 65 to 81% of the time, and over 10 such frames 22 to 34% of the time. So a hit's
  exact frame and place are usually a guess from the curves on both sides. These shares come from
  the output of a tuned version that was later dropped, not from labels.
  A ball that is held, rolling or resting is not found. When our ball and something else both look
  like a ball in flight, the longer and clearer flight wins, and it can be the wrong one. A ball on
  a court behind ours is kept, because the picture doesn't give its depth. Overlay masks also cover
  logos painted on the floor of some courts, so a ball crossing one is lost there and only a short
  gap is filled.
  There is no fall rule and no size gate, because the version with them scored lower on dev.
  So a head or arm that moves fast enough can count as a flight, and a flight can run on into a
  player's arm. A dink that covers under 4 ball widths at under 4 ft/s in the picture is missed.
  The tests for these 3 cases are marked as expected failures. On 2 of 19 dev clips the tracker
  found the ball on at most 5% of the frames.
- Fix: the trained tracker (DESIGN 6.5) should find the ball in front of a player. Masking only
  what is drawn over the video, and not the floor, would fix the logos.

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
- Fix: let eval pick the labeller per kind of gold, or per video, so test eval can score this
  game against Robby's version. Decide which file the game should use before any test number is
  reported.

## Entry format

```
## K1 · Short title

- Where: file and line
- What: what goes wrong, and when
- Fix: the fix, or the plan for it
```

## K16 · The rule decoder confuses a bounce in front of a player with a hit

- Where: `src/dinkdata/events/spot.py`, `_candidate`, and `src/dinkdata/events/decode.py`
- What: the spotter sees only the picture. A ball that bounces just in front of a player, along
  the camera's line of sight, passes the player's wrist in the picture, and a hit from a player
  near the camera also pushes the ball up the picture as a bounce does. In the synthetic tests a
  far player standing over a serve's second bounce turned that bounce into a return. The grammar
  catches it after the serve and the return, which must bounce, but not later in the rally.
  The decoder writes an end reason only when the ball shows it: a net touch, a bounce on the
  hitter's half, an out bounce or a second bounce, each needing a camera. A ball lost after the
  last hit leaves it null, and v0 never writes `fault` or `unexplained`. Rallies that end null
  add nothing to the error counts and don't lower their confidence (K10). Without
  players.parquet each team's half comes from where the serve landed, as the stats read it, so
  a serve that bounces on the server's own side can't be told from one on the receivers' half.
- Fix: in M3, the learned spotter and Viterbi. A 3D check could also help: a bounce's kick fits
  a floor contact at the bounce's floor point, with the speed along the floor kept and the speed
  up reversed.
