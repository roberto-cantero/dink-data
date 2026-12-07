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
  with 95% confidence intervals.
- A change counts as better if the total improves and no camera setup gets worse by more than
  its interval. Results for a setup with only about 2 test games are a warning, not a verdict.
- The baseline for a count stat predicts each player's median count from the training games.
