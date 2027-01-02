# Operations

How we run GPU work and keep spending low. `docs/DESIGN.md` section 11 has the costs, and ADR
0010 records the decision. The M0 ticket for the Docker image and cloud accounts fills in the
exact commands.

## Where things run

| Job | Where |
|---|---|
| Coding, tests, studio, short clips without a GPU | Our MacBooks |
| Interactive GPU work and training | A RunPod pod with a community RTX 4090, or Secure Cloud when community GPUs are unavailable or keep getting interrupted |
| Batch and eval runs over many games | RunPod pods for now. The first ticket that runs batch eval decides whether to add Modal |
| Nightly label backup, and the daily fetch after the prototype | Scheduled GitHub Actions workflows |
| Production | The provider the M4 benchmark picks |

All GPU work uses one Linux Docker image, the same in development and production. The Windows
PCs aren't part of the plan.

## Spending rules

- Choose the cheapest GPU that gives the same result, and accept slower training.
- Never save money on input resolution, model size, labelled data or the accuracy gates.
- Training saves a checkpoint at least every 30 minutes and resumes after an interruption, so
  cheap interruptible GPUs are fine.
- `dink run` writes `run.json` next to each video's outputs, with each stage's device and
  seconds. `dink eval` turns the CUDA seconds into GPU time rows (`docs/EVAL.md`), and accuracy
  PRs show them.

## Who pays

Robby's accounts and card pay for RunPod and Cloudflare R2 for now. Marti is a member of
Robby's RunPod team, so he can start and stop pods but can't change billing. Marti pays Robby
back half of each month's RunPod spend. Spending alerts go to Robby's email, and both owners look at the
month's spend together at the start of each month.

## Guardrails

- The prepaid balance is the cap. Auto-pay stays off, so spending can't pass the balance. When
  the balance reaches $0, RunPod stops every pod.
- Top-ups are $25 at a time, at most $50 a month. A second top-up in one month means both
  owners check the spend together.
- RunPod emails Robby when the balance drops below $5.
- RunPod can't stop a pod when it goes idle, so every pod starts with a 4-hour timer (below).
- No network volume in M0. Pod disks are scratch space and R2 is the lasting store, so a pod
  that stops at $0 loses nothing we need.
- The development budget is $50 a month. A training run that measurably
  improves accuracy can go over it if both owners agree first.

## Secrets

- Each person keeps their own keys in `.env`, which is never committed and which Claude Code
  may not read.
- CI and scheduled workflows read keys from GitHub Actions secrets.
- Pods and serverless jobs get keys from the provider's secret store, never baked into the
  Docker image.

## Before a GPU session

1. Check the balance and this month's spend.
2. Start the pod or job from the Docker image.
3. Terminate the pod when done. The timer is a safety net, and a stopped pod still bills for
   its disk.

## The Docker image

Every pod runs `ghcr.io/roberto-cantero/dink-data`. The `Image` workflow
(`.github/workflows/image.yml`) builds it on GitHub whenever a push to `main` changes the
`Dockerfile`, the code or the lockfile, and tags it `main` and `sha-<commit>`. A pull request that
changes the image gets the tag `pr-<number>`, so it can be tried on a pod before it merges.

The build passes the `sha-<commit>` or `pr-<number>` tag to the image as `DINK_IMAGE_TAG`, and
`dink run` records it in `run.json`. Outside the image it records null. A `pr-<number>` tag moves
with every push to the PR, so read it together with `code_commit`, which says which push ran.

The image holds the NVIDIA CUDA 12.6 base, Python 3.12, every library from `uv.lock` with the
`cv`, `cu126` and `studio` extras and the dev tools, the repo with its git history in
`/opt/dinkdata`, ffmpeg, rclone, runpodctl and an SSH server. It holds no keys.

Its start script, `docker/start.sh`, runs first on every pod:

- It stops the pod after `DINK_STOP_AFTER_S` seconds, 14400 (4 hours) by default. A pod's start
  command can't skip the timer, because the script is the image's entrypoint. Setting
  `DINK_STOP_AFTER_S=0` turns it off, and needs both owners' agreement first.
- It starts SSH with the public keys in your RunPod account settings.
- It then runs the pod's start command, or waits so you can SSH in.

## Keys on a pod

Pods read keys from RunPod secrets, never from the image. The template maps the secrets
`r2_endpoint`, `r2_access_key_id` and `r2_secret_access_key` to the six `RCLONE_CONFIG_R2_*`
variables, so `rclone` and `dink ingest` reach R2 the same way as on a Mac. SSH sessions see
those variables too.

## Starting a pod

Install the CLI once with `brew install runpod/runpodctl/runpodctl`, then run
`runpodctl doctor` and paste your own API key when it asks. The key stays in `~/.runpod/`.
Add your SSH public key in the RunPod console under Settings, SSH Public Keys.

Start a pod from the saved `dinkdata` template, id `w9rs32bv7m`:

```bash
runpodctl pod create --name dinkdata-<handle> --template-id w9rs32bv7m \
  --image ghcr.io/roberto-cantero/dink-data:sha-<commit> \
  --cloud-type COMMUNITY --gpu-id "NVIDIA GeForce RTX 4090"
```

- Pass `--image` with a `sha-<commit>` tag, where `<commit>` is the first 7 characters of a commit
  on `main`, so you know which commit the pod runs. The template alone starts `main`, which moves
  with every build. Until 28 December 2026 it started the old tag `pr-69`. Only an image built on
  `main` gets a `sha-<commit>` tag, after a push that changes the image or a manual run. This prints
  the 7 characters of the newest one:

  ```bash
  gh run list --workflow image.yml --branch main --status success --limit 1 --json headSha --jq '.[0].headSha[:7]'
  ```

- `--cloud-type COMMUNITY` matters, because `runpodctl` picks Secure Cloud by default. Use
  `SECURE` when no community GPU is free.
- `runpodctl ssh info <pod-id>` prints the SSH command once the pod is running. Version 3.0.1
  kept saying `pod not ready` for a pod that was up (#219). `runpodctl pod get <pod-id>` shows the
  SSH address and port, and `runpodctl pod logs <pod-id>` says `SSH is up`. A new host takes about
  4 minutes to pull the image.
- Check a new image on a pod with these commands. The first runs everything CI runs, and the
  second runs the GPU smoke test.

```bash
cd /opt/dinkdata && SKIP=no-commit-to-branch make check
```

```bash
cd /opt/dinkdata && uv run pytest -m gpu -v
```

- Terminate the pod when you're done with `runpodctl pod delete <pod-id>`. A stopped pod still
  bills for its disk.
- For a different timer on one pod, pass `--env` with `DINK_STOP_AFTER_S` and every variable
  from the template below, because a pod's `--env` may replace the template's.
- The pose model runs on the pod's CPU, so the players stage needs CPU cores as well as a GPU (K23 in
  `docs/KNOWN-ISSUES.md`). It starts a thread for each core of the pod's CPU limit. This prints the
  limit, or `None` when the pod has none:

```bash
cd /opt/dinkdata && uv run python -c "from dinkdata.players.models import cpu_limit; print(cpu_limit())"
```

## Training the ball tracker

`dink ball train` trains the tracker of DESIGN 6.5 on every labelled train clip. It reads the
catalog, the calibrations, the ball labels and the videos from local folders, and refuses labels
of any other split. Try a new setting on a Mac first with `--steps 20 --batch 1`, which picks the
Mac's own GPU.

On a pod, copy the inputs from R2 once. List only the videos that have train labels:

```bash
cd /opt/dinkdata && for d in catalog cameras labels/ball; do rclone copy r2:dinkdata/$d data/r2/$d; done
```

```bash
rclone copy r2:dinkdata/videos data/videos --include-from train-videos.txt --transfers 8
```

`train-videos.txt` holds two lines for each video, `<video_id>.mp4` and
`<video_id>.frames.parquet`. Then train with `nohup`, so a lost SSH connection
doesn't stop it:

```bash
nohup uv run dink ball train --version v2 > train.log 2>&1 &
```

- The version is a new name, such as `v2`. A finished version is never replaced.
- It writes `data/r2/models/ball/<version>/`: `model.pt` for `dink run`, `training.json` with the
  settings, label versions, commits and scores, and `resume.pt`.
- It saves `resume.pt` every 10 minutes. After a stop, the same command goes on from there. A pod
  that is deleted loses it, so upload it first if the run isn't finished.
- `--holdout 6` keeps 6 train videos out of training and scores them at every save. Use it to
  compare settings, so dev is only read for the final table.
- `--half` trains on half of the clips, with the same mix of camera setups, and keeps a video's
  clips together. Compare it with a run on all of them to see whether more labels would help.
  `--seed` picks the half, and `training.json` lists the label files it used. It refuses
  `--holdout`, which would take videos out of the half.
- `--sure-rows <run_id>` trains on the rules tracker's sure rows instead of the clicked clips. The
  run holds only train games, each with `ball.parquet`, `ball_tracker.txt` and `backgrounds/`, made
  with `--stages background,ball`. It takes up to 10 clips of 16 frames from each game. Commit
  `fa12ea7` on `main` has the rules tracker that made `rules-train-203`. Check it out to make another
  such run, because #222 deleted that tracker.
- `--sure-check v3` keeps only the sure rows where v3 has its best peak. Use it, because about 1 in
  7 sure rows is wrong, and many of those are heads.
- `--start-from <version>` starts from the weights of a version in `models/ball/`. To pretrain,
  make one version with `--sure-rows` and `--sure-check`, then another on the clicked clips with
  `--start-from`. It refuses `--holdout`, because the version it starts from may have trained on the
  videos held out.

Upload the finished model before you delete the pod:

```bash
rclone copy data/r2/models/ball/v2 r2:dinkdata/models/ball/v2 --immutable --exclude resume.pt
```

`dink run` uses the version in `DEFAULT_TRACKER` (`src/dinkdata/ball/__init__.py`), and stops when
it is about to track the ball and that model isn't in `data/r2/`. A run that doesn't track the ball
needs no model. Copy a version there once, and name it in the run if it isn't the default:

```bash
uv run --env-file .env rclone copy r2:dinkdata/models/ball/v2 data/r2/models/ball/v2
```

```bash
uv run dink run <video_id> --run-id <run_id> --ball-tracker v2
```

Pass the same `--ball-tracker` every time you run that run id again. Without it, `dink run` tracks
the ball again with the default version and replaces the `ball.parquet` that is there.

The same happens to a run from the rule-based tracker, which #222 deleted. Its `ball_tracker.txt`
says `rules` or is missing. That ball can't be made again, so name the stages you want with
`--stages`, or use a new run id.

A finished ball stage isn't run again under the same run id. So a run made before a change to the
tracker's code, such as the linking of #220, keeps its old `ball.parquet`. Use a new run id, or add
`--stages ball` once.

`dink run` warns when the ball isn't the default version's, because `REAL_DETECTION_CONF` is set for
that version. Don't tune rallies on such a run.

## Training the event spotter

`dink events train` trains the event spotter of DESIGN 6.7 on silver labels. It needs no GPU: a
fit on 40,000 made-up frames, about 10 games of labels, took 14 s on a busy Mac.
It reads local files only: the catalog, the calibrations, `labels/silver-events/`, and each game's
`ball.parquet` and `players.parquet` in the run that `--run` names, so the rallies stage doesn't
have to run first. Copy them once:

```bash
uv run --env-file .env rclone copy r2:dinkdata/catalog data/r2/catalog
```

```bash
uv run --env-file .env rclone copy r2:dinkdata/cameras data/r2/cameras
```

```bash
uv run --env-file .env rclone copy r2:dinkdata/labels/silver-events data/r2/labels/silver-events
```

```bash
uv run --env-file .env rclone copy r2:dinkdata/runs/<silver_run> data/r2/runs/<silver_run>
```

Then train:

```bash
uv run dink events train --version v1 --run <silver_run>
```

- The version is a new name, such as `v1`. A finished version is never replaced.
- It reads the latest labels of each game and only the rallies marked as reviewed. The 10 frames
  before each labelled serve count as "nothing", so it learns not to find a hit there (K21). It
  stops at a game that isn't in the train split, before it opens that game's labels.
- It writes `data/r2/models/spotter/<version>/`: `model.pkl` for `dink run`, and `training.json`
  with the settings, the seed, each game's label file, camera, ball tracker and matched hits, the
  commit and the scikit-learn version. The same labels, run files, settings and seed give the same
  model.
- A run can name the players differently from the labels, and the player tracker can swap two
  partners. Training matches the hitter of each labelled hit on its own. For each game it prints how
  many hitters it matched, how many of those are nearest the ball, and how many times partners
  swapped. A hit without a match teaches that it is a hit, but not who hit it.
- `--seed` seeds the random choices. The other settings are in `SpotterConfig`
  (`src/dinkdata/events/train.py`). #283 picked them on the 10 silver games, one camera left out at
  a time. To pick them again when the labels grow, run `scripts/spotter_settings.py`, which has its
  command at the top. Use silver only, never dev.

To see which inputs help, leave out each camera in turn:

```bash
uv run dink events compare --run <silver_run>
```

It prints a Markdown table with the hit, bounce and net F1 and the hitter accuracy on each camera
left out. The number in brackets is how many labelled marks each score rests on. The first rows are
the ball's motion alone. Then each group of inputs joins: `track`, `conf`, `court` and `players`. It
reads the same files as training, needs games from at least 2 cameras and writes nothing.

To get the hit probability of every frame of the silver games, for the rally model of #340:

```bash
uv run dink events hits --run <silver_run>
```

It reads the same files as training and needs games from at least 2 cameras. Each game is judged by
a spotter trained on the games of all other cameras, over the whole recording. It writes to
`data/silver-hits/`, or to the folder that `--out` names, with one folder `<video_id>/` for each game:

- `hits.parquet` has `frame`, `t` and `p_hit` for each row of the game's `ball.parquet`, in the same
  order.
- `candidates.parquet` has the spotter's candidates over the whole recording, in the format of a run.
- `training.json` says what `dink events train` says of a spotter, for the one that judged this game:
  the settings, the run, the commit, the scikit-learn version, and the games and label files it
  learned from. The game itself isn't there, and neither is another game of its camera. It is
  written last, so a folder without it isn't finished. Finished hits are never replaced.

`p_hit` is never NaN. The trees read an input that can't be known as missing, so a frame where the
ball is lost gets a number too. The number doesn't show that the ball was lost there, and
`ball.parquet` does.

The settings are the defaults of `SpotterConfig`, which are also those of spotter `v1`.

The hits stay on your computer. `dink run` never reads them, and R2 has no folder for them.

For each game it prints the rows written, the range of `p_hit`, and how many likely hits a minute
there are inside the reviewed rallies and outside them. Silver covers about 14 rallies in a row from
each game and skips some. A likely hit outside them is in unknown play, so it isn't a mistake by
itself.

To train the rally model of #340 on the same games and those hits:

```bash
uv run dink rallies train --version v1 --run <silver_run> --clips <clips.json>
```

- It needs no GPU. It reads the files that spotter training reads, and the hits in
  `data/silver-hits/` or in the folder that `--hits` names.
- `--clips` is a JSON file with the times of each video's hand-clicked ball clips, such as
  `{"<video_id>": [[12.0, 14.0]]}`. Silver skips a rally that holds such a clip. So the gap around a
  clip may hold a real rally, and it teaches nothing. Every silver game has to be in the file, with
  an empty list when it has no clips.
- It uses the settings in `CHOSEN` (`src/dinkdata/players/play_model.py`), which were picked on
  silver and posted on #340. It picks nothing.
- It writes `data/r2/models/rallies/<version>/`: `model.pkl`, and `training.json` with the settings,
  the commit, the scikit-learn version, and each game's label file, camera, ball tracker and clips.
  It also lists the games and label files that the spotter behind each game's hits learned from. A
  finished version is never replaced.
- It prints the command that uploads the model.

`dink run` doesn't use the rally model yet.

Upload a trained spotter with the command that its training prints. `dink run` uses the version in
`DEFAULT_SPOTTER` (`src/dinkdata/events/__init__.py`), now `v1`, and stops when its model is
missing. So copy it from R2 once on each machine:

```bash
uv run --env-file .env rclone copy r2:dinkdata/models/spotter/v1 data/r2/models/spotter/v1
```

- `--spotter v2` would use another trained version.
- `rally_decoder.txt` in the run's folder names the rally decoder that made the events, now always
  `viterbi`. A run without that file is from before #325 and counts as `greedy`, the decoder deleted in
  #326. Running a `greedy` run again makes its events again. When `--stages` leaves the events stage
  out, `dink run` keeps them and says so.
- `winner_rule.txt` in the run's folder has the rule that picked each rally's winner from the serves
  and the ball. A run without that file is from before #272 and has the serves' winners. Running it
  again makes its events again, or says whose winners it keeps when `--stages` leaves the events
  stage out.
- `--wall-rule` reads a rally's end from the ball's flight when its last touch has no place on the
  floor, such as a wall (#352). It is off by default until both owners have seen the dev read of
  #355. `wall_rule.txt` in the run's folder has the rule with the fixed numbers it uses, or says `no
  wall rule`. A run without that file had none. Pass the same choice every time you run that run id
  again. With another one, or after a change to those numbers, `dink run` makes the events again, or
  says which rule they have when `--stages` leaves the events stage out.
- Pass the same `--spotter` every time you run that run id again. Without it, `dink run` spots the
  events again with the default version, and that includes a run whose events are from the
  deleted rule spotter. `event_spotter.txt` in the run's folder names the version that made the
  events. The rule spotter wrote no such file.
- `dink run` stops when the model is missing or was made with another scikit-learn version, because
  scikit-learn doesn't support reading a model from another version. Train a new version then.
- Loading `model.pkl` can run code that is hidden in it. Only use a model that one of us trained.
- Without `players.parquet` the trained spotter names no hitter, and without a calibration it has no
  `court` inputs. It runs either way. Without players it finds about as much on the silver cameras left
  out of training (hit F1 0.850), but it missed the serve on made-up rallies.
- On 3 dev games `v1` raised hit F1 from the rules' 0.273 to 0.516 and bounce F1 from 0.275 to
  0.542 (#283). The serve search (#322) and the `viterbi` decoder (#325) took them to 0.759 and 0.778.
  That is still far below the M3 gate of `docs/EVAL.md`, so don't show its ball stats
  to players. The report hides them all itself (`docs/STATS.md`, Held back from the report).

## The pod template

The template was made once with this command. Change it with
`runpodctl template update w9rs32bv7m`, which takes the same flags.

```bash
runpodctl template create --name dinkdata --image ghcr.io/roberto-cantero/dink-data:main \
  --container-disk-in-gb 30 --ports "22/tcp" --port-labels "22=ssh" \
  --env '{"RCLONE_CONFIG_R2_TYPE":"s3","RCLONE_CONFIG_R2_PROVIDER":"Cloudflare","RCLONE_CONFIG_R2_NO_CHECK_BUCKET":"true","RCLONE_CONFIG_R2_ENDPOINT":"{{ RUNPOD_SECRET_r2_endpoint }}","RCLONE_CONFIG_R2_ACCESS_KEY_ID":"{{ RUNPOD_SECRET_r2_access_key_id }}","RCLONE_CONFIG_R2_SECRET_ACCESS_KEY":"{{ RUNPOD_SECRET_r2_secret_access_key }}"}'
```
