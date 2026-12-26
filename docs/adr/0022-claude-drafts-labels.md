# Claude drafts calibrations and gold labels, and an owner reviews each one

DESIGN 6.3 has a person click each camera in the studio's Calibrate mode, at about 5 minutes a camera. The catalog has 133 cameras, so that is about 11 hours, and in M1 Robby's time goes to reviewing full-event gold. #50 therefore has Claude draft every calibration, in all three splits, and Robby review each one.

Claude marks rough points on each visible court line, the net tops and the overlay rectangles on the studio's median picture. A script moves each line point to the centre of the painted line and places each corner where its two lines cross. The studio's solver fits the camera, and the studio's save code writes `camera.json` and `clicks.json` under the labeller `claude`. The files are the same as a hand save, so the raw clicks stay available for refits (ADR 0020). The marking script is labelling tooling outside the repo. It is not the automatic calibration of M4.

Drafts go to R2 as soon as Claude has checked their overlay, because #54's baseline and the serve-detector tuning need dev calibrations. Robby reviews every camera on a local page that shows the fitted lines on each of the camera's videos. A rejected camera gets a new version, and no version is overwritten. A run uses a camera's latest version and names it in `events.json`. Eval scores with the version the run names, or the latest when the run names none. So a rejected version means rerunning every run whose `events.json` names it. Tuning uses only cameras Robby has approved. Calibrating isn't training, so drafting the test cameras doesn't touch the held-out data's labels. M4's automatic calibration trains only on the train cameras' approved calibrations.

Each approval is recorded on #50 as the camera, the version, the reviewer and the date. A new version needs a new approval. By 13 December 2026 Robby had approved 132 of the 133 cameras, one of them clicked by hand. #50 leaves out the last one, `c_20e72e442116f3ef`, a train camera with one game, because the lens model can't fit it (K9 in `docs/KNOWN-ISSUES.md`). This needs no contract change, because `camera.json` already names the labeller.

A draft's held-back error tests less than a hand calibration's. The draft places each corner where its two snapped lines cross, and the leave-one-out refit keeps those line points, so it mostly predicts a corner from the lines that placed it. So #165 judges a calibration by the review error, which also drops the line points near the keypoint it predicts. Its thresholds come from the approved calibrations of train and dev cameras and are in `docs/COURT.md`. Test cameras don't count, because we never tune on test data.

## One rule for every label Claude drafts

Calibrations, full-event gold and rally-level gold follow the same rule when Claude drafts them:

- One owner reviews every draft. The reviewer, the result and the date are recorded, on #50 for calibrations and on #52 for gold.
- A draft counts as gold, or as an approved calibration, only after that owner approves it.
- A correction gives a new version. Every run that used a rejected calibration is rerun, and every eval that used corrected gold is scored again.

Robby reviews the calibrations and the full-event gold. Marti reviews the rally-level gold Claude drafts for Marti.

They differ in where a draft lives. A calibration draft goes to R2 under the labeller `claude`, because runs need it before the review. A full-event draft goes to `labels/gold-drafts/<video_id>/claude/v<n>.json`, which eval never reads. Robby's reviewed file goes to `labels/gold-events/` under `robby`. Eval takes the first labeller in alphabetical order, so a `claude` file in `labels/gold-events/` would be scored in place of Robby's. Both files are kept and neither is overwritten, so comparing them shows every correction Robby made.

Rally-level drafts follow a third path. Claude's drafts started on Marti's Mac, with every version kept. Since 15 December 2026 (#183) they are also in R2 under `labels/gold-drafts/<video_id>/claude/rallies/`, with their player crops, which eval never reads. Marti's review saves the corrected version as a new file under `marti` in `labels/gold-rallies/`, and only that file is gold. So the labeller on the gold file names the reviewer, and nothing was overwritten. One game, `v_f4e1fdd7f6e97da4`, has only Claude's draft. Marti hasn't reviewed it, so it isn't gold.

Ball clicks follow the same rule from 14 December 2026, when Robby asked Claude to label the first clips for #155, 19 on dev and 42 on train. Claude looks at every frame of a clip and marks the ball's centre, or that it can't be seen, without opening anything the tracker wrote. The drafts stay on Robby's Mac until Robby has reviewed them, and go to `labels/ball/` in R2 after that. Until then they set the rule-based tracker's thresholds and measure it, and every number from them says they are unreviewed. Two Claude sessions labelled the first 6 dev clips without seeing each other's marks. They agreed on which of the 360 frames show the ball, and their marks were a median of 0.9 px and at most 7 px apart. That measures care, not truth, because two sessions of one model can make the same mistake.

Robby reviewed all 61 clips on 15 December 2026 and approved every one. Robby moved the mark on 2 frames of one train clip, where the draft had said the ball couldn't be seen. In one other train clip, `v_f6d8761f5947fb1f` from frame 20176, the draft follows a ball that rolls in from another court while our ball is in a player's hand. Robby approved it anyway, because the clip doesn't show where our ball was before, and it is train data only. The reviewed files go to `labels/ball/<video_id>/robby/v1.parquet` in R2. Claude's drafts stay on Robby's Mac, so eval reads the reviewed files, the same path as rally-level gold. The dev scores in #155 don't change, because no dev mark moved.

A second batch of 36 clips followed on 22 December 2026 for #217, 19 on dev and 17 on test, to measure the trained tracker. A seeded script picked every clip, and the rule and the seed were on #217 before it ran. The dev clips are one per calibrated dev camera, centred on a gold serve, hit or rally end. The test clips are random moments in or close to a rally, spread across the camera setups. Nobody opened tracker output while picking, drafting or reviewing, and drafting test clips trains and tunes nothing.

Robby reviewed all 36 on 22 December 2026. Robby approved 35 without moving a mark and marked the test clip `v_c74939f440f3fab6` from frame 1668 again in full, because the draft followed a ball on another court. Robby's marks show the ball in 43 of its 60 frames. So a draft can mark a ball and still follow the wrong one. In a clip with more than one ball, the reviewer first checks which ball is ours. The reviewed files go to `labels/ball/<video_id>/robby/` in R2 as new versions, and the drafts stay on Robby's Mac.

A third batch of 25 clips, all on train, followed on 22 December 2026 for #218, to train the tracker on the moments it needs most: 10 rally ends, 7 serves, 5 hits near a player and 3 far balls. 18 come from low down-the-line cameras, 4 from high ones and 3 from diagonal ones. Train games have no gold, so Claude found the moments by looking at frames, and opened no tracker output while picking or drafting. #218 lists each clip's kind and camera setup.

Robby reviewed all 25 on 22 December 2026 and approved every one, 24 of them without moving a mark. In `v_4f0de0e191a4ddbf` from frame 8930, Robby marked the ball in 13 frames where the draft had said it couldn't be seen. So a draft can also miss a ball that a person can find, and the reviewer checks the frames marked as not visible too. The reviewed files are `labels/ball/<video_id>/robby/v1.parquet` in R2, and the drafts stay on Robby's Mac.

Six of the 42 train clips Robby approved on 15 December were missing from R2 until 22 December 2026, because the upload took label files from before those clips were added. The first trained tracker, v1 in #230, was trained without them. They are now in R2 as `v2` files that keep every reviewed `v1` row, so R2 holds 67 reviewed train clips, 4,020 frames.

## Full-event gold

DESIGN 9 had the two owners label 12 full-event games by hand, 6 each, at 3 to 5 hours a game. Claude now drafts 11 of them, including Marti's share. Robby watches every rally, fixes the marks and confirms each winner. In the first game Robby changed 1 of 258 marks, and the review of one 28-rally game took about 20 minutes.

A draft starts from the game's rally-level gold, which gives the rally times, the servers and the player pictures. Claude then looks at video frames around every rally and marks each hit, bounce and net touch. A script that follows yellow-green pixels gives a rough ball path that shows where to look. Drafting uses nothing from `dink run` and none of the models eval scores, so the gold doesn't lean toward them. Where a game's camera is calibrated, a script may also show bounces in feet as a check.

The trade-off is that a reviewer can miss what the draft missed, so this gold is weaker evidence than labels made from nothing. A low change count can't tell a good draft from a reviewer who trusted it too much. Two games measure this:

- The agreement game is the twelfth game. Both owners label it by hand, without a draft or each other's labels, so human agreement and the hit and bounce targets still come from two people.
- Marti also labels one of the 8 test games by hand, without seeing Claude's draft or Robby's version. `dink eval agreement` compares Marti's labels with Robby's reviewed version. No test number from this gold is reported before that comparison. Eval uses Marti's file for that game, because `marti` sorts before `robby`, unless `--gold-labeller` says otherwise. Since 20 December 2026 eval uses Robby's file (see Gold owners below).

### One game does both jobs (15 December 2026)

Robby decided on 15 December 2026 to merge the two games in the list above into one, so Marti labels one game by hand instead of two. The agreement game is now `v_642722c65f9a99e5`, a test game. Marti labels it by hand without seeing Claude's draft or Robby's version. Robby's version is a reviewed Claude draft, in which Robby checked every rally and changed about 4 of 198 marks. `dink eval agreement` compares Marti's hand labels with Robby's reviewed version. That one comparison is the blind check of Claude's drafts, and its F1 sets the hit and bounce targets for the events gate.

The pipeline is scored against reviewed-draft gold, so the distance from an independent hand label to that gold is a fair ceiling for what the pipeline could score. The change saves each owner 3 to 5 hours of hand labelling.

It gives up a measure of two people labelling from nothing. Robby started from a draft, so an error that the draft and Robby share could lower agreement, and a lower agreement makes the target easier to reach. The safeguard was fixed before anyone compared the labels: if hit or bounce F1 is below 0.95, both owners go through every difference before that F1 becomes the target. What they learn may change the labelling rules and the gold. It never tunes a model or threshold, because the game is a test game.

`v_302f86d1c02f74a0` is no longer the agreement game. It becomes an ordinary dev game that Claude drafts and Robby reviews. The split stays at 4 dev and 8 test games, and Claude drafts all 12. The agreement game no longer has to be a dev game.

### The result and the target (15 December 2026)

`dink eval agreement v_642722c65f9a99e5 --labellers robby marti` ran on three pairs of versions.

| Run | Versions | Hit F1 | Bounce F1 | Net F1 |
|---|---|---|---|---|
| Blind | Marti v6 against Robby v1 | 0.986 | 0.954 | 0 |
| Rules settled | Marti v12 against Robby v2 | 0.991 | 0.962 | 1.000 |
| Reconciled | Marti v15 against Robby v3 | 1.000 | 1.000 | 1.000 |

Marti saved v1 to v6 without seeing Claude's draft or Robby's version, so v6 is Marti's last blind version. After v6, Marti saw the differences from Robby's v1. v7 added net marks and v8 changed three end reasons, and v8 against Robby v1 gives the same hit and bounce F1 with net F1 0.762. Most of the blind gap came from end-reason rules nobody had written down, which `docs/LABELLING.md` now lists. The owners then went through every difference. In the reconciled files every hit, bounce and net touch matches within 2 frames, and one rally end still differs by 26 frames.

Only the blind run measures two people labelling apart. The later runs measure consensus, so they can't set a target. The events target is hit F1 0.986 and bounce F1 0.954, so with the 0.03 margin the pipeline needs at least 0.956 for hits and 0.924 for bounces. Both are above the 0.95 safeguard, so no difference review was needed before the target was set. The reconciled files are this game's gold. `dink eval agreement` reads each labeller's latest version, so a new run scores the reconciled files, and the blind run's inputs are kept as Marti v6 and Robby v1.

### Gold owners (20 December 2026)

Eval took the first labeller in alphabetical order, so test eval scored the pipeline on the agreement game against Marti's hand labels. Every other full-event game is scored against Robby's reviewed drafts. Robby asked on #187 for this to be fixed before the test read at the end of M2 (K15). `--gold-labeller robby` didn't fix it, because it picked one labeller for every kind of gold and so dropped the rally-level gold that only Marti labelled.

The owners agreed in #199 that each kind of gold has a gold owner, the person who reviews it. Robby owns full-event gold and ball clicks, and Marti owns rally-level gold. Foot and named foot clicks have no owner. When a video has two labellers of a kind, eval uses the owner's latest version. It falls back to alphabetical order when the owner has no file or the kind has no owner. `--gold-labeller <kind>=<handle>` overrides one kind. So test eval scores the agreement game's events against Robby's reviewed version and keeps Marti's rally-level gold. `dink eval agreement` still reads the two labellers it is given.

A draft still never goes to `labels/gold-events/`. On a game without Robby's file, eval would fall back to the draft and score it as gold.

## Silver labels for the event spotter (26 December 2026)

In M3, Claude also drafts the event spotter's first training labels, about 14 rallies in a row from each of 10 train games. Both owners agreed on this on 26 December 2026. DESIGN 6.7 and 9 had people correct the rule-based spotter's output instead, but in the run `dev-v7-222` that version's game log holds only 27% of the gold hits on dev.

Robby reviews every rally, as for gold. These labels differ from gold in four ways:

- They train, and no gate is measured on them. Checked labels go to `labels/silver-events/` and Claude's drafts to `labels/silver-drafts/`, both as game logs. Eval reads neither, and a test must show that.
- A silver rally needs no winner. Gold still needs one on every rally that isn't a replay.
- Claude may look at the trained ball tracker's path to find where to look. Claude still checks every mark against the video, also where the tracker loses the ball. Gold drafts still use nothing from `dink run`.
- One game goes first as a pilot. The other nine are drafted once Robby's changes come to fewer than 1 in 20 of the draft's marks. Each mark Robby corrects, adds or removes counts as one change, so a mark Claude missed counts too. Otherwise the method is fixed and a second game is the pilot.

Claude drafted most of the gold as well. If Claude makes the same mistake in both, the spotter learns the mistake and the gold rewards it. So the review of each game records how many marks Robby changed, added and removed, by kind, next to the total. Those counts go on the game's ticket. The agreement game stays the independent check, because Marti labelled it by hand without seeing the draft.

## Where the pictures go and where the tooling lives

Drafting a calibration sends the camera's median picture, which shows the facility's logo, to Anthropic. PickleCam's go-ahead for the prototype covers this. The median pictures go nowhere else. Drafting gold also sends Anthropic video frames that show the players. This covers full-event gold and rally-level gold. Robby confirmed on 13 December 2026 that PickleCam's go-ahead covers these frames too. Robby confirmed on 26 December 2026 that it also covers frames from training games, which Claude sees when it drafts ball clicks and silver labels. Robby's review pages stay on Robby's Mac.

The marking scripts for calibrations, full-event gold and silver labels, and the review page builders, live in a local folder on Robby's Mac, outside the repo, and only Robby's Claude sessions run them. Saved calibrations refit without them, because `clicks.json` keeps the clicks. A new or moved camera can get a new draft from that script, or a hand calibration in the studio's Calibrate mode by anyone.
