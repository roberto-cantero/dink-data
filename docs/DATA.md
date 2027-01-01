# Data, storage and privacy

Where data lives, how we get it, and the rules that keep personal data out. `docs/DESIGN.md`
sections 8 and 11 have the reasoning, and ADRs 0006, 0007, 0017 and 0018 record the decisions.

## Storage

All files live in one Cloudflare R2 bucket named `dinkdata`. R2 has no object versioning, so
labels, calibrations and patches are written once to versioned paths and never overwritten. A
nightly scheduled job copies `labels/` and `cameras/` to a second bucket as a backup.

```
catalog/catalog.parquet                              list of known videos, no personal data
catalog/id_map.parquet                               our ids to PickleCam session ids, private
videos/{video_id}.mp4                                sample and gold videos, no audio
videos/{video_id}.frames.parquet                     frame timestamps
cameras/{camera_id}/v{n}/camera.json                 calibrations
cameras/{camera_id}/v{n}/clicks.json                 the clicks each calibration was fitted from
labels/gold-events/{video_id}/{labeller}/v{n}.json   full-event gold
labels/gold-drafts/{video_id}/claude/v{n}.json       Claude's drafts of full-event gold, never read by eval (ADR 0022)
labels/gold-drafts/{video_id}/claude/rallies/v{n}.json Claude's drafts of rally-level gold, never read by eval (ADR 0022)
labels/gold-rallies/{video_id}/{labeller}/v{n}.json  rally-level gold
labels/ball/{video_id}/{labeller}/v{n}.parquet       ball clicks
labels/feet/{video_id}/{labeller}/v{n}.parquet       foot clicks (foot_labels contract)
labels/named_feet/{video_id}/{labeller}/v{n}.parquet named foot clicks (named_foot_labels contract)
labels/silver/{video_id}/{run_id}/                   patch.json and the patched events.json
labels/silver-events/{video_id}/{labeller}/v{n}.json checked hits, bounces and net touches for training
labels/silver-drafts/{video_id}/claude/v{n}.json     Claude's drafts of silver-events, never used for training
runs/{run_id}/{video_id}/                            pipeline outputs, run.json with each stage's status, device and seconds, and ball_tracker.txt with the ball tracker version that made ball.parquet
models/{name}/{version}/                             checkpoint, config, eval results
models/ball/v{n}/                                    model.pt and training.json of a trained ball tracker
models/spotter/v{n}/                                 model.pkl and training.json of a trained event spotter
models/rallies/v{n}/                                 model.pkl and training.json of a trained rally model (#340)
eval/{run_id}.csv                                    metric history
eval/agreement/{video_id}.csv                        agreement between two labellers on one video
```

`labels/gold-drafts/` also holds Claude's rally-level drafts, with their player crops, under
`claude/rallies/` so they never clash with a full-event draft of the same game.

Silver event labels have two homes, because they start in two ways. Eval reads neither.

- `labels/silver/` holds corrections to a pipeline run, from M4's review mode on. Each folder
  belongs to one run. It keeps the patch and the run's `events.json` with the patch applied, so
  the labels point back to the model output they correct.
- `labels/silver-events/` and `labels/silver-drafts/` hold labels made from the video, with no
  run behind them. Claude drafts them and a person checks every rally (ADR 0022). They follow the
  gold folders' layout, with a labeller and a version, and each file is a game log like
  `labels/gold-events/`. Only `silver-events` trains.

Silver has no folder for rally labels. The `rallies.json` format needs a score for every rally
and a game that starts at its first serve, and silver covers a stretch of rallies without a
score. The game log already holds each rally's times and server.

During M0 to M3, R2 is the shared development store for the games, labels, calibrations and
models. The prototype's `dink run` never reads R2: it reads models from a local folder. After
the prototype, R2 holds results, not videos. Workers read each video from Bunny, process
it and keep the JSON outputs and report, about 0.5 MB a video. Per-frame tracks and rendered
reel MP4s are deleted after 30 days.

## Setting up R2

Both buckets, `dinkdata` and `dinkdata-backup`, are on Robby's Cloudflare account. Each has
Standard storage, automatic location and no public access. There are three R2 account API
tokens, each with Object Read & Write.

| Token | Buckets | Where the key lives |
|---|---|---|
| `dinkdata-robby` | `dinkdata` | Robby's `.env` |
| `dinkdata-marti` | `dinkdata` | Marti's `.env` |
| `dinkdata-ci-backup` | `dinkdata`, `dinkdata-backup` | GitHub secrets `R2_BACKUP_ACCESS_KEY_ID` and `R2_BACKUP_SECRET_ACCESS_KEY` |

The account's S3 endpoint is in each `.env` and in the GitHub secret `R2_ENDPOINT`. No key can
read `dinkdata-backup` except the CI key. To restore from the backup, Robby creates a
short-lived token on that bucket in the dashboard.

To set up a Mac, install Homebrew and run the wizard from the repo root:

```bash
scripts/r2-setup.sh
```

The wizard asks first whether you are creating the buckets and keys. Robby answers yes once. It
then walks him through the dashboard, writes his key to `.env` and sets the three GitHub
secrets. It never saves Marti's key. Robby sends that in a password manager share or a
disappearing Signal message, never by email, Slack or GitHub. Everyone else answers no and
pastes the endpoint and key they were sent. Both runs install rclone with Homebrew, write,
read and delete a test file in `dinkdata`, and offer to upload the local `labels/` folder.

rclone has no config file here. The `r2` remote comes from six `RCLONE_CONFIG_R2_*` variables
in `.env`, so pass the file to every rclone command:

```bash
uv run --env-file .env rclone lsf r2:dinkdata
```

The studio uploads its own saves when it runs with `uv run --env-file .env`. It saves to the
local `labels/` folder first, then uploads with `--immutable`, and anything that didn't upload
goes at the next save. Before each save it downloads that folder's versions from R2, so a new
version numbers after one saved on another Mac. Labels saved with `--local`, or before the
studio uploaded them, go up with this command:

```bash
uv run --env-file .env rclone copy labels r2:dinkdata/labels --immutable --exclude '.*'
```

`--immutable` never overwrites a file and stops if a file in R2 differs from yours.

`dink calibrate` uploads its own saves and keeps a copy in `data/cameras/`. `load_camera` reads
that folder, and this command downloads every calibration there:

```bash
uv run --env-file .env rclone copy r2:dinkdata/cameras data/cameras --immutable
```

`dink run` doesn't read `data/cameras/`. It reads the calibrations in `data/r2/cameras/`, so
copy them there with the command below after a new calibration.

`camera_for_video` in `dinkdata.court.calibration` finds a video's calibration for `dink run`.
It reads the video's `camera_id` from the catalog and returns the highest version under
`cameras/{camera_id}/`, or none when the camera has no calibration, which stops the run. It
reads through the same kind of store as `dink eval`, and `dink run` always gives it the local
`data/r2/`. A video missing from the catalog stops with an error, unless `dink run --camera`
names its camera, which needs no catalog. `dink eval` already has the catalog row, so it calls
`latest_calibration` from the same module with the row's `camera_id`.

`dink eval` reads `data/r2/` by default, a local folder laid out like the bucket, so it runs
offline. `dink run` reads its catalog, calibrations, ball tracker and trained event spotter too, and
writes its runs there. It stops when it has to track the ball or spot the events and the model is
missing. `docs/OPERATIONS.md` has the commands that copy them. `event_spotter.txt` beside a
run's other files has the version of the spotter that made its events, and `rally_decoder.txt` names
the rally decoder, now always `viterbi`. A run without that file, or whose file says `greedy`, has
events from the decoder deleted in #326. `dink run` makes those again when it runs the events stage.
Without that stage it keeps them and says so. `winner_rule.txt` has the rule that picked the winners
(#272). `dink run` treats a run with another rule there, or without that file, the same way.
`wall_rule.txt` has the rule that read ends at a wall (#352), with the fixed numbers of
`events/flight.py`, or says `no wall rule`, as it does unless the run was made with `--wall-rule`. A
run without that file had no wall rule. A run that asks for another wall rule than its events have
is treated the same way as one with other winners.

For an eval, fill the folder with the catalog, the calibrations, the gold labels without the
reference crops, and the run to score:

```bash
uv run --env-file .env rclone copy r2:dinkdata/catalog data/r2/catalog
uv run --env-file .env rclone copy r2:dinkdata/cameras data/r2/cameras
uv run --env-file .env rclone copy r2:dinkdata/labels data/r2/labels --exclude 'crops/**'
uv run --env-file .env rclone copy r2:dinkdata/runs/<run_id> data/r2/runs/<run_id>
```

An eval on `data/r2/` appends its rows to `data/r2/eval/{run_id}.csv` on that machine only,
and says so. The shared history in R2 comes from `uv run --env-file .env dink eval --r2`, which
reads and writes the bucket directly.

The `Backup` workflow (`.github/workflows/backup.yml`) runs every day at 04:17 UTC and can be
started by hand from the Actions tab. It copies `labels/` and `cameras/` from `dinkdata` to
`dinkdata-backup` inside R2 with `--checksum --immutable`, so it compares size and hash, not
dates. It never deletes or overwrites. Then it checks that `dinkdata` still has every backed-up
file. The run fails if one has changed or is missing. The repo is public, so its log shows only
counted messages with the file paths cut out. To see which files failed, Robby runs the same
`rclone check` with a short-lived token that can read both buckets. Videos, runs and models
aren't backed up.

Labels and calibrations are normally never removed. If one has to go, such as after a privacy
request, first delete each Mac's local copy, because the studio uploads any label that R2 is
missing. Robby then deletes the file from `dinkdata`, and last from `dinkdata-backup` with a
short-lived token that can write to that bucket. If the backup copy goes first, the next run
copies the file back. The backup fails every night until both copies in R2 are gone.

## Ids

- `video_id`, `camera_id` and `facility_id` are HMAC-SHA256 hashes of PickleCam's ids, keyed
  with a secret in `.env`. Nobody without the key can recompute or reverse them.
- The map back to PickleCam session ids lives only in `catalog/id_map.parquet` in R2.
- An id is a prefix (`v_`, `c_` or `f_`) and the first 16 hex characters of the HMAC. The key
  is `DINKDATA_ID_KEY` in `.env`. For a game downloaded by hand, run
  `uv run --env-file .env dink id video` and paste the session id at the hidden prompt. It
  prints only the id, and `dink catalog sync` gives the same id later (ADR 0016).

## Getting videos for the prototype

The prototype needs about 150 games, not a live feed (ADR 0018). We download them from the
PickleCam facility dashboard, which costs PickleCam about $1.50 in Bunny bandwidth.

1. Both owners pick the held-out test facilities first, at least one per camera setup, and
   write them into the catalog notes. Nobody downloads, labels or trains on those facilities
   except for test labels.
2. Robby picks the games from training facilities, spread across facilities, cameras, court
   colours and game lengths, and skips recordings under 5 minutes. He downloads each one's
   1080p MP4 from its watch page within 14 days of upload, before PickleCam deletes it. We
   asked PickleCam whether a script may download from the dashboard's links instead.
3. `dink ingest` prepares each downloaded MP4 (section "Ingesting a game" below).
4. The prepared games live in R2 and in each owner's local `data/videos/`, never in the repo.

A new recording's MP4 appears a few minutes after its original upload and HLS stream, because
Bunny encodes it last. Download a game only once its watch page plays.

### Ingesting a game

Install ffmpeg once with `brew install ffmpeg`. If the browser named the download after its
title, rename it first, such as to `game.mp4`, because the title holds the session id. Then
run:

```bash
uv run --env-file .env dink ingest game.mp4 --split train
```

Ingest asks for the session id twice, then the facility as the dashboard names it and the
court number, all at a hidden prompt. It then:

- copies the video without its audio, metadata or chapters, using `-map 0:v:0 -c copy`, to
  `data/videos/<video_id>.mp4`
- reads every frame's timestamp with ffprobe and an MD5 of every decoded picture with
  ffmpeg, and writes `videos/<video_id>.frames.parquet`. A gap of about n usual frame lengths
  marks n - 1 dropped frames, and a picture equal to the one before is a duplicate
- gives the game its `video_id`, `facility_id` and `camera_id` with the same HMAC as `dink id`.
  A camera is one court at one facility, so `camera_id` hashes `<facility>/court<N>`
- uploads the video and its frames, then adds a row to `catalog/id_map.parquet` and to
  `catalog/catalog.parquet`, with `fetched` true and `uploaded_at` null. `setup` is copied
  from the camera's other rows, so it is null only while the camera has no calibration

`setup` stays null until the camera is calibrated. A `dink calibrate` save sets it on every row
of that camera, with the same conditional write, so a concurrent ingest's row is kept. A game
ingested later takes the setup from the camera's rows.

`--split` is needed only for the first game of a facility. Later games of that facility take
its split, and a different `--split` is an error. Ingest prints "new facility" or "known
facility", so a typo in the facility name shows up before it splits one facility in two.

Both owners can run ingest at the same time. Ingest writes the catalog and id map with a
conditional write, so an overlapping ingest makes it re-read and retry instead of losing rows
(K3 in `docs/KNOWN-ISSUES.md`). If two first ingests from a new facility pick different splits,
the one that writes second fails with the split error. Run it again with the split it names.

Running ingest again on the same game uploads only the files missing from R2, and does nothing
once the game is complete. It prints only opaque ids and frame counts, and removes the session
id, facility and file path from any error.

### A game filmed by another camera

`camera_id` comes from the court typed at ingest, and that court isn't always the one in the
picture. In #166, 4 games showed the view of another camera at their facility, so their own
camera's calibration missed the paint by 7 to 8.5 px. To give such a game the id of the camera
that filmed it, run:

```bash
uv run --env-file .env dink assign-camera <video_id> <camera_id>
```

It changes `camera_id` and `setup` on that one catalog row, with the same conditional write as
ingest. The game takes the setup and the calibration of the camera it is given. That camera must
already have a game at the same facility, so a mistyped id is an error.

`catalog/id_map.parquet` keeps the court that was typed and its camera id, so the original id
isn't lost. Ingesting the same game again with the same court keeps the assigned camera. A later
game on that court still gets the court's own id. `dink run` reports it when the lines miss the
paint (`docs/COURT.md`, "The camera-moved check").

If the game was its old camera's only one, that camera leaves the catalog. The command can't give
the game back to it, and a later game on that court has no `setup` until the camera is calibrated
again. There is no command yet for a camera that really moved and needs an id of its own.

## After the prototype: the read-only endpoint

Every Bunny Stream library key can also delete videos, so no Bunny key leaves PickleCam. Once
the prototype is approved, the PickleCam backend developer exposes one read-only call,
protected by a token kept in `.env` (ADR 0017), built around what PickleCam already runs.

| Call | Returns |
|---|---|
| `GET /dinkdata/recordings?since=&page=` | A paged list across facilities: `session_id`, `facility_id`, `camera_id`, `started_at`, `stopped_at`, `uploaded_at`, `expires_at`, `library_id`, `video_id` and `mp4_url`, the download link for the 1080p MP4 |

The call returns no personal data. PickleCam builds `mp4_url`, so a change to its link format
or pull zone needs no change on our side. `dink catalog sync` reads it, and `dink fetch`
downloads each new game's MP4, then the original upload, then the HLS stream, which it remuxes
with `ffmpeg -c copy`.

## PickleCam's answers

We sent the spec and four questions on 20 October 2026, and the backend developer answered the
same day.

| Question | Answer |
|---|---|
| Can you add the read-only call? | Not now. The priority is a working prototype, and automatic intake waits until after it |
| Which camera models are installed? | Hard to find out. Training on several lenses makes the models more robust, and we calibrate each camera from its own video anyway (ADR 0004) |
| Can you turn on MP4 fallback for one library? | Our report was wrong. That video's MP4 wasn't encoded yet when we checked. All six libraries have MP4 fallback on |
| Who pays our download bandwidth? | PickleCam. Even the whole library would cost about $150, so cost work waits until the prototype is good |

## What the dashboard showed

On 20 October 2026 we answered the other backend questions ourselves from the PickleCam
facility dashboard and Bunny's file headers, across six facilities. We read headers and each
MP4's index only, never a whole video.

| Question | Finding |
|---|---|
| Are original uploads kept? | At 1 of 6 libraries. The original there is about 4 times the size of the MP4 |
| Is MP4 download on, and at what resolution? | On at all 6 libraries, at 1080p only. No library has a 720p version |
| Is the title format the same everywhere? | Yes. Every title is `court<N>_<sessionId>` |
| Do dropped frames survive Bunny's encoding? | Yes. Bunny rounds each frame time to a 1/30 s grid but keeps the gaps. One MP4 had 7 double-length gaps, and one original had 7 drops in 25 minutes |
| How long do videos stay? | 14 days after upload, at every facility |
| When are the courts busiest? | From about 10 AM to 10 PM local time, most of all from 6 to 10 PM |
| What size is a game? | 0.14 to 0.43 GB for 10 to 15 minutes of 1080p MP4 |
| Which camera models are installed? | Not visible. The dashboard shows only `court1`, `court2` and so on, and the files name only the recording software |

PickleCam also has a small highlights feature. A highlight is a fixed 30-second clip that a
command at the court creates, and 3 of 250 recordings we checked had one. Nothing picks
highlights automatically, so DinkData's reels are new.

## Keys

- Each person or service has its own R2 key in `.env` or a CI secret, limited to the buckets
  it needs ("Setting up R2" above).
- After the prototype, only the fetch workflow holds the endpoint token.
- Claude Code may not read `.env`.

## Privacy rules

1. No emails, facility names, session ids or Bunny ids go into the repo, issues, PRs, logs or labels.
2. No footage or frames go into the repo. Test fixtures are synthetic.
3. No audio is stored.
4. Player photos and reels stay in `runs/` and go only to the players in that game. The rally
   labeller's reference crops, one photo per player per game, are the one exception. They stay
   next to their labels in the private `labels/` folder in R2 and its backup, and never go into
   the repo.
5. DinkData stores no contact details.
6. Agents work only from issues the two owners wrote.
7. Robby confirmed for PickleCam on 17 October 2026 that all games may be used for this project.
