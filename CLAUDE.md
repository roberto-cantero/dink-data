# CLAUDE.md

<!-- Read at the start of every Claude Code session in this repo. Keep it under 150 lines.
     Put detail in docs/ and link to it. -->

## Project

DinkData turns a PickleCam recording of a doubles pickleball game into per-player stats and
highlight reels. The pipeline finds the court, ball and players, builds a game log of rallies,
hits, bounces and rally winners, and pure functions turn the game log into stats and reels.

DinkData is a standalone app first. The goal of M0 to M3 is a prototype whose stats and reels
are accurate and reliable enough to show PickleCam's CEO, built on about 150 games downloaded
by hand. Integration with PickleCam, automatic intake, delivery to players and production cost
are M4 work, after PickleCam approves the prototype (ADR 0018). Don't build them before then.

`docs/DESIGN.md` is the source of truth for what we build and why. Read the section for your
area before starting. If another doc disagrees with it, follow `DESIGN.md` and flag the
conflict in your PR. `GLOSSARY.md` fixes the words we use. `docs/adr/` records decisions.

Stage: setup phase. M0 starts once its tickets are on the board (`docs/DESIGN.md` section 14).

## Commands

Rows marked _planned_ don't exist yet. If you couldn't run something, say so.

| Purpose | Command |
|---|---|
| Install with CPU PyTorch and git hooks | `make setup` |
| Install on a GPU machine (always pair `cv` with `cpu` or `cu126`) | `uv sync --extra cv --extra cu126` |
| Lint and format check | `make lint` |
| Type check | `make typecheck` |
| Unit tests | `make test` |
| Full pre-PR check: lint, types, tests and pre-commit hooks | `make check` |
| CLI | `uv run dink --help` |
| Regenerate `contracts/*.schema.json` after changing a contract model | `uv run dink contracts export` |
| Opaque id for a hand-downloaded game | `uv run --env-file .env dink id video` |
| Prepare a hand-downloaded game and upload it to R2 (needs `brew install ffmpeg`) | `uv run --env-file .env dink ingest game.mp4 --split train` |
| Upgrade saved v1 rally labels to v2 | `uv run dink contracts upgrade-rallies` |
| Label rallies in the browser (video in `data/videos/<video_id>.mp4`) | `uv run --env-file .env dink studio --rallies <video_id> --labeller <handle>` |
| Label hits, bounces and net frame by frame, on top of rally gold | `uv run --env-file .env dink studio --label <video_id> --labeller <handle>` |
| Review Claude's silver draft of a train game, with no rally gold and no winners | `uv run --env-file .env dink studio --label <video_id> --silver --labeller <handle>` |
| Count the marks a silver review changed, added and removed | `uv run dink silver-changes <video_id> --labeller <handle>` |
| Click feet on 25 serve frames, on top of rally gold | `uv run --env-file .env dink studio --feet <video_id> --labeller <handle>` |
| Name and click the 4 players on 25 rally frames, the marker gold | `uv run --env-file .env dink studio --named-feet <video_id> --labeller <handle>` |
| Make a 2-second clip folder for a CVAT ball task | `uv run dink ball clip <video_id> --start <frame> --split <split>` |
| Convert a CVAT ball export to `ball_labels` | `uv run dink ball convert <clip_folder> <export.zip> --labeller <handle>` |
| Train the ball tracker on the train clips, on a GPU pod (`docs/OPERATIONS.md`) | `uv run dink ball train --version v2` |
| Run with another ball tracker or event spotter than the default. Trained versions come from `data/r2/models/`, and `rules` needs no model | `uv run dink run <video_id> --run-id <run_id> --ball-tracker v1 --spotter rules` |
| Build the design PDF to read it locally. Git ignores it and the `Design PDF` workflow builds it, so a PR never needs this | `make design-pdf` |
| Run the built stages on a recording into `data/r2/runs/` (video and frames in `data/videos`; catalog, calibrations and the models of the ball tracker and event spotter in `data/r2`) | `uv run dink run <video_id> --run-id <run_id>` |
| Accuracy eval on a local copy of the bucket in `data/r2`. Add `--r2` to read R2, which needs `uv run --env-file .env` | `uv run dink eval --run <run_id> --split dev` |
| Before and after table of two scored runs, for an accuracy PR | `uv run dink eval --run <new> --against <old>` |
| Agreement of two labellers on one video, for the events gate | `uv run dink eval agreement <video_id> --labellers <a> <b>` |

## Layout and ownership

Robby is `@roberto-cantero` (`owner:Robby`). Marti is `@probablynotmarti` (`owner:Marti`).

| Path | What | Owner |
|---|---|---|
| `src/dinkdata/data/`, `video/` | catalog, sampling, fetch, frame-accurate reading | Robby |
| `src/dinkdata/court/` | calibration, floor mapping, visibility | Robby |
| `src/dinkdata/ball/` | background images, ball tracker | Robby |
| `src/dinkdata/events/` | event spotter, rally grammar | Robby |
| `src/dinkdata/stats/`, `report/` | stats and the report | Robby |
| `src/dinkdata/players/` | detection, tracking, ids, serve states, game mode, rallies | Marti |
| `src/dinkdata/serves/` | serve sequence, rally winners, internal score replay | Marti |
| `src/dinkdata/highlights/` | reel selection and rendering | Marti |
| `src/dinkdata/contracts/`, `eval/`, `studio/` | file formats, evaluation, labelling tool | both |
| `src/dinkdata/run/` | `dink run`: the stage list and running stages in order | both |
| `tests/` | mirrors `src/dinkdata/`, synthetic fixtures only | the area it mirrors |

Ask before changing the other owner's area or `studio/`. The CI review blocks the PR until
the other owner agrees in a comment on the ticket or the PR.

## Rules

- **Time.** Use frame timestamps. Never compute time as `frame / 30`, because PickleCam videos
  drop frames. A pre-commit check catches it.
- **Court.** Positions are in feet (`docs/COURT.md`). The court mapping is only valid for
  points on the floor, such as feet and bounces, never a ball in the air. One exception: the
  trained event spotter may read where the ball would be if it were on the floor, as a hint and
  never as its place. No hardcoded pixel thresholds.
- **Score.** Never show players the score or a number derived from it (final score, games
  won, points scored, rallies won, rule deviations). Players often mis-score, so nothing may
  depend on the score being right (ADR 0019). An internal score is weak evidence at most.
- **Contracts.** File formats are pydantic models in `src/dinkdata/contracts/`, with generated
  JSON Schemas in `contracts/`. Validate files at run time. Every detection has `conf`.
  Every contract change needs both owners' approval. A change to the fields, their types or
  what their values mean also needs a version bump. A description fix that makes the docs
  match the files already written doesn't.
- **Corrections.** Human corrections are patches on top of model output, never overwrites.
- **Stats.** Definitions live in `docs/STATS.md`. Code must match them, and every rule gets a
  unit test from a hand-written game log.
- **Accuracy.** Any change to a model, threshold or rule puts the `dink eval` table, before
  and after, in the PR (`docs/EVAL.md`). Test sets are whole held-out facilities. Never train
  or tune on test data. Gold labels never train.
- **Data and privacy.** Data lives in the Cloudflare R2 bucket `dinkdata` (`docs/DATA.md`).
  Never commit videos, frames, checkpoints, labels or `.env`. No emails, facility names,
  session ids or Bunny ids in code, commits, issues, PRs or logs.
- **Cost.** GPU work runs on cloud GPUs in one Docker image. Use the cheapest GPU that gives
  the same result, but never cut quality to save money (`docs/OPERATIONS.md`).
- **Platform.** Code runs on macOS for development and Linux for GPU work, not Windows. Use
  `pathlib`. Pick the device automatically (cuda, mps, cpu). Load no files or models at
  import time.
- **No legacy code.** Don't reuse code from the `legacy-prototype` tag or TrackNetV3. Write
  from the papers and `docs/DESIGN.md` (ADR 0001).

## Writing

Docs, comments, issues and PRs follow the unslop rules:
- Write plain, active sentences, one idea each.
- No AI filler words (crucial, delve, leverage, robust, seamless).
- No em dashes, arrows in prose, or inline-header lists.
- Say what something does or give the number, not how it feels.

## Known problems

`docs/KNOWN-ISSUES.md` lists known bugs. Check it before working in an area, and add to it when
you find a new one. ADR 0001 lists the prototype's lessons.

## Agent skills

We build with Matt Pocock's skills (`mattpocock-skills` plugin): `/grill-with-docs`, `/to-spec`,
`/to-tickets`, `/implement` (one ticket per fresh session, test-first), `/code-review`, `/pr`
and `/retro`. `docs/DESIGN.md` section 12.2 describes the flow.

Every PR gets a fresh Claude review in CI (`.github/review-prompt.md`, ADR 0021). Its `review`
check must pass and every finding must be resolved before you merge. Run `/code-review` before
`/pr` so CI finds nothing new. Only files in `.github/CODEOWNERS` need the other owner.

### Issue tracker

GitHub Issues on `roberto-cantero/dink-data`, via `gh`. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default roles (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Boundaries

- **Never:** commit secrets, `.env` files, data or checkpoints · push to `main` ·
  change `contracts/` alone · disable tests or lint rules to make a check pass ·
  put footage, personal data or client details in code, commits, issues, PRs or logs
- **Ask first:** new dependencies · contract or schema changes · the other owner's area ·
  CI or eval config · changing a stat definition · spending beyond the monthly budget
- **Go ahead:** everything else inside the ticket
