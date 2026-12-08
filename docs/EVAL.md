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
- Eval uses each video's latest gold version. When a video has two labellers, as the agreement
  game does, `--gold-labeller <handle>` picks one. Without it, eval takes the first handle in
  alphabetical order and says so. The table lists the label versions it used.
- A stage with no run file on any video of the split has the status `not run`. If only some
  videos have the file, the gold videos without it count as all missed (see Matching). A file
  that is present but invalid stops the command. A metric whose inputs don't exist yet, such as
  GPU time, foot error or the marker check, has the status `not measured` and a reason.
- `dink eval --run <new> --against <old>` compares two runs from their CSV rows. It prints each
  metric's change and the verdict per camera setup (see Comparing two runs). The flag is
  `--against`, not `--baseline`, because baseline already means the median-count prediction.
- `dink eval agreement <video_id>` scores one labeller's gold as if it were a run, against the
  other's. It writes `eval/agreement/{video_id}.csv`, and the events gate reads its F1.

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
  this rule, skipping hard videos would raise recall and coverage.
- Hits, bounces and net events match one to one, per type, within 2 frames, by frame index.
  Matching comes before the gold game limit: a run event that matches a gold event counts even
  if it falls just outside the gold game, as a first serve found 1 frame early does. Only
  unmatched run events outside every gold game are left out.
- A rally matches when its start and its end are both within 0.5 seconds, compared by time.
  Rally rows use rally-level gold, and full-event gold where a game has it. Games match by the
  largest overlap in time, and players by id, so a partner swap counts as an error.
- A ball position more than 10 px from the click counts as a false positive and a false
  negative. "Ball rows" below says which frames count toward the gate.
- Gold bounces store pixels. Eval maps them to feet with the run's camera calibration and
  judges in or out from the court zones. A video without a calibration has no bounce-position
  rows.

## Metrics

| Stage | Metric |
|---|---|
| Calibration | Held-back error: mean leave-one-out pixel error over the keypoints |
| Ball | Precision, recall and F1 within 10 px at 1080p, also at 5 and 20 px, and the median error |
| Players | Partner identity at the serve, for the near and far team separately. Foot error in feet on foot clicks. Hitter identity is the Attribution row |
| Serve states | Server, side and team accuracy |
| Rallies | Start and end within 0.5 seconds, and missed or extra rallies |
| Hits, bounces, net | Precision, recall and F1 within 2 frames, about 67 ms |
| Attribution | Hitter accuracy among matched hits |
| Bounces | Position error in feet, in/out accuracy and close-call rate |
| Rally winners | The share of rallies whose winning team matches gold, reported separately for settled rallies (the other team or the same server serves next), rallies the serves can't settle (the partner serves next) and each game's last rally, which has no next serve. Replays are left out. Also reported for games with and without rule deviations in the gold labels |
| Stats | For each stat, the share of player-games off by at most 1 and the mean error, next to the same numbers for the median-count baseline. Only player-games where the run shipped the stat and gold has a value count |
| Highlights | The share of clips containing the whole rally, and the share with the marker on the right player |
| Coverage | Among player-games where gold has a value, the share where the run shipped the stat, overall and per camera setup |
| GPU time | GPU-seconds per video for each stage, as information. The cost-per-video target waits for M4 |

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

## Comparing two runs

`dink eval --run <new> --against <old>` prints each metric's old and new value with both
intervals, the change and a verdict. Nothing is scored again. The numbers come from each run's
latest eval on the split, and the output says which eval that was. Runs that share no split are
refused. `--split` is needed only when both runs were scored on dev and on test.

- A setup is worse by more than its interval when its new value is past the bad end of the old
  run's interval. A smaller loss is "within interval".
- A gain is "better" when the new value is past the good end of the old run's interval. A smaller
  gain is "better, within interval", because it can be noise.
- The verdict on the `all` line covers the whole metric. It is "better" or "better, within
  interval" only if the total improves and no setup is worse by more than its interval. A setup
  measured in only one of the evals can't be checked, so the metric gets no verdict instead.
- A setup with 2 or fewer games gets a warning, and so does a total with 2 or fewer games. Such a
  setup never stops a metric from being better. The `all` line names it if it is worse by more
  than its interval or is measured in only one eval, unless the total is itself a warning.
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
| Serve states | Server identity at or above the target set after the M0 spike, for near and far teams | M2 |
| Rally winners | The winning team matches gold on at least 95% of test rallies, provisionally. The share is also reported for rallies the serves can't settle | M2 |
| Rally reels ship | At least 95% of clips contain the whole rally | M2 |
| Ball v1 | Recall and precision of at least 90% at 10 px on test frames with a clicked or hidden ball | M2 to M3 |
| Ball stats ship | Each stat off by at most 1 in at least 90% of test player-games, better than the baseline, and at or above the coverage floor for each setup | M3 |
| Events | F1 no more than 0.03 below human agreement, provisionally | M3 |
| Beta | A week of reviewed games in which reviewers change fewer than 1 stat in 10 | M4 |
| Cost | Measured compute plus bandwidth under $0.01 a video on the chosen provider | M4 |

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
  comes from the dev gold player-games. Scoring dev itself leaves out the game being judged.
- A stat beats the baseline when its off-by-1 share is higher, or the shares tie and its mean
  error is lower. For a stat that is 0 to 2 in nearly every player-game, the baseline's share is
  close to 100%, so the mean error decides.
- "Off by at most 1" compares the value of a count stat, the numerator and the denominator of a
  percentage, and each bucket of a depth stat. The landing map is judged through bounce
  position error instead.
