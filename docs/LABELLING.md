# Labelling

How to make each label set. Labels are files that point into the unchanged video by frame and
timestamp. `docs/DESIGN.md` section 9 explains why each set exists, and ADRs 0011 and 0013
record the decisions.

## Label sets

| Set | Purpose | Size | Tool |
|---|---|---|---|
| Full-event gold | Measure events and per-player stats. Never trains | 12 games: 4 dev, 8 test from held-out facilities. Claude drafts all 12 and Robby reviews them (ADR 0022) | Studio events mode, from M1 |
| Rally-level gold | Measure rally winners, serve states, game boundaries and reel clip edges, and how often players break the serving rules | About 50 more games: 20 dev, 30 test | Minimal rally labeller, from M0 |
| Ball clicks | Train the ball tracker (about 4,000 frames) and measure it (about 1,000 test frames) | 2-second clips | CVAT, from M0 |
| Foot clicks | Measure foot position error | About 200 test serve frames | Studio |
| Named foot clicks | Measure whether the reel marker is on the right person | About 200 test rally frames | Studio |
| Silver | Train the event spotter | About 14 rallies from each of 10 training games in M3, drafted by Claude and reviewed by Robby (ADR 0022), then beta corrections | Studio |
| Agreement game | Check Claude's drafts and set the hit and bounce targets | One of the 8 test games, labelled by Marti by hand and compared with Robby's reviewed draft | Studio |

Every save goes to a versioned path with the labeller's name, such as
`labels/gold-events/<video_id>/<name>/v<n>.json`. Nothing is overwritten.

## Rules for every label

- Label what happened on court, including the players' own rule breaks. Mark a rule break as a
  rule deviation instead of correcting it.
- Use the player id convention: p1 is the first server in the recording, p2 is p1's partner,
  p3 receives the first serve and p4 is p3's partner.
- If you can't see something, mark it as not visible. Never guess.
- The rally for serve is the first rally of its game (next section).

## The rally for serve

Some groups play one rally to decide which team serves first. Both owners agreed on #298 that it
counts as the game's first rally everywhere, test labels included.

- Start the game before this rally, and mark its server, side, end and winner like any other
  rally. The server is the player who hits first. Don't mark it as a replay.
- In a new label file, name the players from this rally. Its server is p1 if this is the
  recording's first game.
- Press F to mark it as the rally for serve. Only a game's first rally can have this mark. The
  score check then starts at `0-0-2` with the rally after it, so it never asks for a rule
  deviation because of this rally.
- Warm-up and practice before the game still don't count.

When you add a missing rally for serve to an older file, check the player names too. If p1 doesn't
hit first in it, or p3 doesn't receive it, rename the players so that they do. Rename them in every
label file of that recording: rally gold and its player pictures, full-event gold and named foot
clicks. Save each file as a new version, and upload them together. To correct a test label, look
only at the video, never at a run's results.

Why: it is real play, we found no clear way to tell it from a normal first rally, and the rule works
whether or not a group plays one. The cost is that its first hit may not be a proper serve, so one
player's serve stats in that game can be slightly off.

## Rally-level gold, about 10 minutes a game

Use the studio's rally mode, a local web page. Get the video's id with
`uv run --env-file .env dink id video`, and save the video as `data/videos/<video_id>.mp4`,
the same name it has in R2. Then open it by id, so no file name reaches your shell history:

```
uv run dink studio --rallies <video_id> --labeller <your handle>
```

1. Press G where the first game starts, before the rally for serve if there is one.
2. Press C and click p1, p2, p3 and p4 once each. The page keeps a crop of each player beside
   the timeline, so you can tell partners apart later. Crops are saved next to your
   labels and uploaded with them to R2, never to the repo.
3. Play the game. At each serve press S, the server (1 to 4) and the side they stand on
   (L or R). Press F on a rally for serve.
4. When the ball is dead, press E, then A or B for the team that won the rally, or P for a
   replay. Every rally needs a winner, except a last rally the recording cuts off. Players often break the serving rules, so the page
   never decides a winner from the next serve. It only checks yours against it.
5. A red rally doesn't fit the rules. Fix your marks, or press D and pick the rule deviation
   the players made. The page suggests one when it can.
6. Press G where the game ends, or Shift+G if the recording cut it off. Pick the target if it
   isn't 11.
7. Save with the Save button or Cmd+S. The server checks the file against the contract and
   writes `labels/gold-rallies/<video_id>/<handle>/v<n>.json`. Each save is a new version.

The page shows the score as played so you can spot rule breaks. The score and deviations stay
in the gold labels, where they measure how often players get the score wrong, and never reach
a player (ADR 0019). The page stores times in seconds, not frames (ADR 0015). Files saved before 21 October 2026
use `dinkdata.rallies/v1` and no longer load. Run `uv run dink contracts upgrade-rallies` to
save each one as a new v3 version, then re-check every winner, because v1 filled many in from
the next serve. Label only side-out games for now. The labeller can't record a rally-scoring
game yet, so skip one and tell both owners. Python owns every rule: the score
replay is `dinkdata.serves.replay`, and the checks and the file are `dinkdata.studio.rally`.

## Ball clicks in CVAT

Claude drafted the first 61 clips without CVAT, and Robby reviewed them on 15 December 2026
(ADR 0022). The reviewed files are under the labeller `robby`.

Clips are 2 seconds long (60 frames) and come from training or test games. CVAT never gets
the MP4, because it numbers and decodes frames its own way, which broke the prototype's labels.
`dink ball clip` decodes the frames with our reader and saves each one as a JPEG named by its
real frame number, with a `manifest.json` that the converter uses to map CVAT's frames back.
A test in `tests/ball/test_cvat.py` checks that converted frames line up with the video across
dropped frames.

### Set up CVAT once

Run CVAT on your Mac with Docker Desktop, or use CVAT's cloud plan.

```bash
git clone https://github.com/cvat-ai/cvat
```

Before the first start, save this as `docker-compose.override.yml` in the `cvat` folder. It
keeps CVAT on your own Mac, so no one else on the network can reach the frames. It also runs
CVAT's server images under Rosetta, because CVAT publishes them for Intel only.

```yaml
x-intel: &intel
  platform: linux/amd64

services:
  traefik:
    ports: !override
      - 127.0.0.1:8080:8080
      - 127.0.0.1:8090:8090
  cvat_ui: *intel
  cvat_server: *intel
  cvat_worker_annotation: *intel
  cvat_worker_chunks: *intel
  cvat_worker_consensus: *intel
  cvat_worker_export: *intel
  cvat_worker_import: *intel
  cvat_worker_quality_reports: *intel
  cvat_worker_utils: *intel
  cvat_worker_webhooks: *intel
```

Then, inside the `cvat` folder, start it and make your account. The first start downloads a
few GB:

```bash
docker compose up -d
```

```bash
docker exec -it cvat_server bash -ic 'python3 ~/manage.py createsuperuser'
```

Open http://localhost:8080 and sign in. Use `localhost`, because CVAT answers `127.0.0.1`
with "404 page not found". Create a project named `ball` with one label, `ball`, of type
Points. Every task goes in this project.

### Make a clip

Save the video as `data/videos/<video_id>.mp4`. Take the split from the game's catalog row.
Pick a start frame inside a rally, for example from your rally labels.

```bash
uv run dink ball clip <video_id> --start <frame> --split train
```

It writes `data/cvat/<video_id>_f<start>/`, which git ignores, and prints the task name.

### Click the ball

1. In the `ball` project, create a task. Give it the exact name the clip command printed.
   The converter refuses an export whose task name doesn't match the clip folder.
2. Upload every `frame_*.jpg` in the clip folder, not `manifest.json`. Under Advanced, keep
   sorting as Lexicographical and leave start frame, stop frame and frame step empty.
3. Open the job. Draw a points shape with 1 point as a Track, on the ball's centre.
4. In a smooth flight you may click every few frames. CVAT fills the frames between along a
   straight line. Check each filled frame and click again where it is off.
5. When the ball leaves the picture or is hidden, press O on that frame to mark the track
   outside. If you can't see the ball, mark it outside. Never guess. When it comes back, draw a
   new track or switch outside off.
6. Keep one ball track on screen at a time. The converter refuses a frame with two balls.

### Export and convert

1. Export the task with Actions, then Export task dataset, in the "CVAT for video 1.1" format,
   without images.
2. Convert it:

   ```bash
   uv run dink ball convert data/cvat/<video_id>_f<start> <export.zip> --labeller <handle>
   ```

   It writes `labels/ball/<video_id>/<handle>/v<n>.parquet` with one row for every frame of
   the clip. A clicked frame has `clicked` true. A frame CVAT filled has `clicked` false. A
   frame marked outside, or with no ball, is not visible.
3. Each conversion is a new version that holds the latest version's rows plus this clip's.
   Converting a fixed clip again replaces that clip's rows in the new version. Older versions
   stay as they are.
4. Upload with the `rclone copy labels` command in `docs/DATA.md`.

## Calibrating a camera, about 5 minutes

1. Run `dink calibrate <camera_id>`. It opens a browser page with the median of about 25
   frames from one of the camera's videos, which removes the players. A key switches to a
   single frame when the median blurs a line. `--from v<n>` reopens a saved version's clicks,
   rectangles and setup on that version's video, and saving still makes a new version. For a practice run that never saves to R2, add `--local --video
   <video_id>`. `--local` doesn't download anything, so `data/videos/` must already hold both
   `<video_id>.mp4` and `<video_id>.frames.parquet`. Get a missing `frames.parquet` with
   `uv run --env-file .env rclone copyto r2:dinkdata/videos/<video_id>.frames.parquet
   data/videos/<video_id>.frames.parquet`.
2. Click each keypoint the court diagram highlights, at the centre of the painted line. S
   skips one that isn't visible, Backspace undoes the last click, and you can drag a placed
   point. A 4x loupe follows the cursor. You need at least 4 keypoints.
3. For each named line, click 3 to 5 points spread along it, then press Enter. S skips a line.
4. Click the three net tops, where the top of the net crosses above each sideline and the
   centre line.
5. Press R, then drag a rectangle over the watermark and over the facility logo. Press R again
   to go back to the points. A new calibration starts with the latest version's rectangles, so
   check they still cover the overlays. Remove one in the side panel, or undo with Backspace.
6. Press F to fit. Check that the fitted court sits on the painted lines, and look at the 3
   worst keypoints. Fix or skip a point and fit again if one is off.
7. Confirm the suggested camera setup (down-the-line low, down-the-line high or diagonal) and
   save. The fit fills in the setup menu with its suggestion and shows the camera's height and
   turn. Pick another setup if the suggestion is wrong, and the page keeps your pick. The tool
   writes `camera.json` and `clicks.json` as a new version, uploads both, and sets the setup on
   the camera's catalog rows. With `--local` the catalog isn't touched.

## Full-event gold, 3 to 5 hours a game by hand

In M1, Claude drafts every full-event game, and Robby reviews every
rally in events mode (ADR 0022). Each draft is kept in
`labels/gold-drafts/<video_id>/claude/v<n>.json`, which eval never reads. The reviewed file goes
to `labels/gold-events/` under Robby's name. Never put a draft there. Robby is the gold owner of
full-event gold, but on a game without Robby's file eval would score the draft as gold
(`docs/EVAL.md`). To label a game by hand, use the studio's events mode.

1. Calibrate the camera first if needed.
2. Rally pass at 2× speed: press S at each serve contact and D when the ball is dead. S moves
   the nearest rally start and D the nearest rally end. R moves whichever of the two is nearer.
3. Event pass, frame by frame:
   - H then a player number at each contact;
   - B then a click at each bounce, or X if the bounce is out of view or the ball hits a wall,
     fence or ledge (see End reasons);
   - N for the net.
4. Confirm the proposed end reason and winner of each rally.
5. The studio flags any rally where the score doesn't fit the rules. Mark it as a rule
   deviation if the players really did it, otherwise fix your labels.
6. Save.

Start with 2 dev and 2 test games so the eval has data early, then continue to 12.

### End reasons

The end reason says what happened after the last paddle touch. Robby agreed these rules by 15
December 2026, and Marti labels by them. On 26 and 28 December 2026 Robby added the rules for a
ball that hits a wall before the floor.

- `net`: the ball touched the net before the floor and didn't get over.
- `unreturned`: the ball came off a paddle and never crossed the net, without touching the net
  first. A bounce on the hitter's own side counts, even a short one into their own kitchen. So
  does a ball that goes sideways, backwards or straight up. It needs a paddle touch. A serve
  that bounces on the server's own side is labelled `unreturned`, and the stats count it as a
  serve fault. A ball that never crosses the net and hits a wall, fence or ledge on the hitter's
  own side before the floor is `unreturned` too. Mark that touch with X and don't mark the floor
  bounce after it.
- `out`: the ball crossed the net and landed outside. On a serve, a bounce in the kitchen or in
  the wrong service court also counts. So does a ball that crosses the net and hits a wall, fence
  or ledge before the floor. Mark that touch with X and don't mark the floor bounce after it. A
  curtain or netting around the court counts as a wall.
- `double_bounce`: the ball landed in, then bounced again before anyone hit it, including after
  a swing and miss. A ball that lands in and then hits a wall, fence or ledge untouched also
  counts. Mark that touch with X, because a click means a spot on the floor.
- `fault`: another rule break, such as the ball hitting a player, both partners hitting it, or
  a kitchen volley.
- `unexplained`: the video doesn't show why.

With `net`, `out` or `unreturned`, the last hitter's team lost. With `double_bounce`, it won.
Out calls follow what the players did, but click the bounce where it really landed.

### Where a rally ends

A rally ends when the ball dies. That is the net touch that stops it, the first out bounce, the
second bounce, or for `unreturned` the first floor touch after the paddle. It can also be the touch
on a wall, fence or ledge, on either side of the net. Whichever comes first ends the rally.
A shot that bounces on the hitter's own side ends the rally at that bounce, even if the ball then
touches the net. Don't mark that later net touch. A fault ends when play stops. Mark nothing after
the end.

## Silver labels for the event spotter

Silver labels train the event spotter. Claude drafts them from train games, and Robby reviews
every rally in events mode (ADR 0022). The rules for hits, bounces, net touches, end reasons and
rally ends are the ones for full-event gold above. Three things differ:

- Events mode starts from Claude's draft, so the game needs no rally gold.
- A rally has no winner and the page never asks for one. A rally is reviewed once you settle its
  start, end and end reason, and the saved winner is null.
- The server is the player who hits first. When a rally's first mark isn't a hit, the first hit
  may be the return, so the draft's server stays and the page tells you to mark the serve. Nobody
  checks the side the server stood on, so the page doesn't show it.

To review a game:

1. Open the draft. This downloads it and the video from R2:

   ```bash
   uv run --env-file .env dink studio --label <video_id> --silver --labeller <handle>
   ```

   It works on train games only. The split comes from the catalog in R2, and the studio refuses a
   dev or test game. Without R2, `--local --split train` opens the copies already on this Mac.
2. Watch the rally, then check each mark in the table. To move a mark or change its click, select
   it, press Delete and mark it again. To change a hitter, select the hit and press H and the
   player.
3. Press J to go through the start, the end and the end reason, and Enter to accept each one. The
   draft's end reason is only a proposal until you accept it or pick another with E.
4. Save with Cmd+S. Each save is a new version in `labels/silver-events/<video_id>/<handle>/`,
   here and in R2. You are done when every rally says reviewed and the page says "0 to check".
5. Count what the review changed, and post the table on the game's ticket:

   ```bash
   uv run dink silver-changes <video_id> --labeller <handle>
   ```

The command compares your latest file with Claude's latest draft and counts the hits, bounces and
net touches you changed, added and removed. A mark counts as changed once when its frame, hitter,
click or kind differs, so a hit you turned into a bounce is one changed hit. A mark that moved more
than 0.15 seconds counts as one removed and one added. Rallies you haven't reviewed are left out.

You can't add or remove a rally on the page. If the draft misses one or has one too many, ask
Claude for a new draft version. The studio keeps the rallies you reviewed or edited and takes the
rest from the new draft. Save once more before you count.

Once a review has started, a new draft must keep every rally you reviewed mark for mark. The
reviewed file doesn't say which draft a rally was reviewed on, so `silver-changes` stops when
Claude's drafts differ on a reviewed rally. Otherwise Claude's own changes would count as yours. If
one draft has every rally as it was when you reviewed it, name that draft with
`--draft-version <n>`. That is the case when Claude redrafted a rally only before you reviewed it.

Claude's drafts go to `labels/silver-drafts/<video_id>/claude/v<n>.json`. Eval reads neither
folder, and silver never goes in `labels/gold-events/`.

## Agreement

The agreement game is the test game `v_642722c65f9a99e5`. Marti labels it by hand, without
seeing Claude's draft or Robby's reviewed version. `dink eval agreement` compares Marti's labels
with Robby's version, with Robby first:
`dink eval agreement v_642722c65f9a99e5 --labellers robby marti`. That shows how far a
reviewed draft is from a hand label, and its F1 sets the hit and bounce targets. No test number
from the full-event gold is reported before that (ADR 0022).

The blind run, Marti v6 against Robby v1, gave hit F1 0.986 and bounce F1 0.954, which set the
targets. Later versions came after both owners saw each other's labels, so they don't (ADR 0022).
`dink eval agreement` reads each labeller's latest version.

If hit or bounce F1 is below 0.95, both owners go through every difference before that F1
becomes a target. What they learn may change these rules and the gold. It never tunes a model
or threshold, because the agreement game is a test game.

`dink eval --split test` scores the pipeline on this game against Robby's reviewed version,
because Robby is the gold owner of full-event gold. It keeps Marti's rally-level gold, because
Marti owns that kind (`docs/EVAL.md`). Its notes say which labeller it used for each kind.
