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

Rally-level drafts follow a third path. Claude's drafts stay on Marti's Mac, with every version kept, and were never uploaded. Marti's review saves the corrected version as a new file under `marti` in `labels/gold-rallies/`, and only that file goes to R2. So the labeller on the R2 file names the reviewer, and nothing was overwritten. One game, `v_f4e1fdd7f6e97da4`, has only Claude's draft. Marti hasn't reviewed it, so it isn't gold.

Ball clicks follow the same rule from 14 December 2026, when Robby asked Claude to label the first clips for #155, 19 on dev and 42 on train. Claude looks at every frame of a clip and marks the ball's centre, or that it can't be seen, without opening anything the tracker wrote. The drafts stay on Robby's Mac until Robby has reviewed them, and go to `labels/ball/` in R2 after that. Until then they set the rule-based tracker's thresholds and measure it, and every number from them says they are unreviewed. Two Claude sessions labelled the first 6 dev clips without seeing each other's marks. They agreed on which of the 360 frames show the ball, and their marks were a median of 0.9 px and at most 7 px apart. That measures care, not truth, because two sessions of one model can make the same mistake.

## Full-event gold

DESIGN 9 had the two owners label 12 full-event games by hand, 6 each, at 3 to 5 hours a game. Claude now drafts 11 of them, including Marti's share. Robby watches every rally, fixes the marks and confirms each winner. In the first game Robby changed 1 of 258 marks, and the review of one 28-rally game took about 20 minutes.

A draft starts from the game's rally-level gold, which gives the rally times, the servers and the player pictures. Claude then looks at video frames around every rally and marks each hit, bounce and net touch. A script that follows yellow-green pixels gives a rough ball path that shows where to look. Drafting uses nothing from `dink run` and none of the models eval scores, so the gold doesn't lean toward them. Where a game's camera is calibrated, a script may also show bounces in feet as a check.

The trade-off is that a reviewer can miss what the draft missed, so this gold is weaker evidence than labels made from nothing. A low change count can't tell a good draft from a reviewer who trusted it too much. Two games measure this:

- The agreement game is the twelfth game. Both owners label it by hand, without a draft or each other's labels, so human agreement and the hit and bounce targets still come from two people.
- Marti also labels one of the 8 test games by hand, without seeing Claude's draft or Robby's version. `dink eval agreement` compares Marti's labels with Robby's reviewed version. No test number from this gold is reported before that comparison. Eval uses Marti's file for that game, because `marti` sorts before `robby`, unless `--gold-labeller` says otherwise.

## Where the pictures go and where the tooling lives

Drafting a calibration sends the camera's median picture, which shows the facility's logo, to Anthropic. PickleCam's go-ahead for the prototype covers this. The median pictures go nowhere else. Drafting gold also sends Anthropic video frames that show the players. This covers full-event gold and rally-level gold. Robby confirmed on 13 December 2026 that PickleCam's go-ahead covers these frames too. Robby's review pages stay on Robby's Mac.

The marking scripts for calibrations and full-event gold, and the review page builders, live in a local folder on Robby's Mac, outside the repo, and only Robby's Claude sessions run them. Saved calibrations refit without them, because `clicks.json` keeps the clicks. A new or moved camera can get a new draft from that script, or a hand calibration in the studio's Calibrate mode by anyone.
