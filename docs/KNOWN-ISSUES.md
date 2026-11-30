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

## Entry format

```
## K1 · Short title

- Where: file and line
- What: what goes wrong, and when
- Fix: the fix, or the plan for it
```
