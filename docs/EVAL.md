# Evaluation

How we measure accuracy and cost. Code in `src/dinkdata/eval/` follows this file.
`docs/DESIGN.md` section 10 has the reasoning, and ADR 0013 records the decision.

## The command

`dink eval --run <run_id> --split dev` or `--split test` compares a pipeline run with the gold
labels. It prints a markdown table for the PR, broken down by camera setup, and appends the
results to `eval/{run_id}.csv` in R2. A small synthetic version runs in CI.

## Metrics

| Stage | Metric |
|---|---|
| Calibration | Held-back error: mean leave-one-out pixel error over the keypoints |
| Ball | Precision, recall and F1 within 10 px at 1080p, also at 5 and 20 px, and the median error |
| Players | Partner identity at the serve, for the near and far team separately. Hitter identities that match gold. Foot error in feet on foot clicks |
| Serve states | Server, side and team accuracy |
| Rallies | Start and end within 0.5 seconds, and missed or extra rallies |
| Hits, bounces, net | Precision, recall and F1 within 2 frames, about 67 ms |
| Attribution | Hitter accuracy among matched hits |
| Bounces | Position error in feet, in/out accuracy and close-call rate |
| Rally winners | The share of rallies whose winning team matches gold, reported separately for rallies the serves settle (the other team or the same server serves next) and rallies they can't (the partner serves next), and for games with and without rule deviations in the gold labels |
| Stats | For each stat, the share of player-games off by at most 1 and the mean error, next to the same numbers for the median-count baseline |
| Highlights | The share of clips containing the whole rally, and the share with the marker on the right player |
| Coverage | The share of stats shipped, overall and per camera setup |
| GPU time | GPU-seconds per video for each stage, as information. The cost-per-video target waits for M4 |

## Comparing two runs

`dink eval --run <new> --against <old>` prints each metric's old and new value with both
intervals, the change and a verdict. Nothing is scored again. The numbers come from each run's
latest eval on the split, and the output says which eval that was. Runs that share no split are
refused. `--split` is needed only when both runs were scored on dev and on test.

- A setup is worse by more than its interval when its new value is past the bad end of the old
  run's interval. A smaller loss is "within interval".
- The verdict on the `all` line covers the whole metric. It is "better" only if the total
  improves and no setup is worse by more than its interval. A setup measured in only one of the
  evals can't be checked, so the metric gets no verdict instead of "better".
- A setup with 2 or fewer games gets a warning, and so does a total with 2 or fewer games. Such a
  setup never stops a metric from being better, but the `all` line names it if it got worse or
  is measured in only one eval.
- The games are the recordings on that setup with the gold the metric uses, because a recording
  usually holds one game. Calibration needs no gold, so it counts calibrations. Rows don't record
  which gold recordings a metric left out. If a run skipped some, check the game count of rows
  over matched items or shipped stats by hand.
- Each scorer declares whether its metrics are better when higher, better when lower, or only
  information. A metric that declares nothing gets no verdict.
- A row that isn't `ok` in both evals is listed under the table. If the evals used different
  gold versions, the output lists the differences.

## Gates

| Gate | Requirement | Milestone |
|---|---|---|
| Partner identity | Measured for near and far teams, with a target agreed before M2 starts | M0 spike |
| Serve states | Server identity at or above the target set after the M0 spike, for near and far teams | M2 |
| Rally winners | The winning team matches gold on at least 95% of test rallies, provisionally. The share is also reported for rallies the serves can't settle | M2 |
| Rally reels ship | At least 95% of clips contain the whole rally | M2 |
| Ball v1 | Recall and precision of at least 90% at 10 px on test clicks | M2 to M3 |
| Ball stats ship | Each stat off by at most 1 in at least 90% of test player-games, better than the baseline, and at or above the coverage floor for each setup | M3 |
| Events | F1 no more than 0.03 below human agreement, provisionally | M3 |
| Beta | A week of reviewed games in which reviewers change fewer than 1 stat in 10 | M4 |
| Cost | Measured compute plus bandwidth under $0.01 a video on the chosen provider | M4 |

## Rules

- Nobody trains or tunes on test data. Training uses silver labels only, and gold never trains.
- Test sets come from whole held-out facilities, covering every camera setup.
- Every change to a model, threshold or rule includes the eval table from before and after,
  with 95% confidence intervals.
- A change counts as better if the total improves and no camera setup gets worse by more than
  its interval. Results for a setup with only about 2 test games are a warning, not a verdict.
- The baseline for a count stat predicts each player's median count from the training games.
