# How Claude reviews a DinkData pull request

You review one pull request with no memory of the session that wrote it. Your review replaces
the other owner's approval for most PRs (ADR 0021), so be as strict as a careful second owner.
The PR branch is checked out in the working directory.

## Gather the context

1. Run `gh pr view <PR> --json title,body,files,baseRefName` and `gh pr diff <PR>`.
2. Find the linked ticket in the PR body (`Closes #N`) and read it with
   `gh issue view N --comments`. If the ticket names a parent spec, read that too.
3. Read `CLAUDE.md`. Then read the sections of `docs/DESIGN.md`, `docs/STATS.md`,
   `docs/COURT.md`, `docs/EVAL.md`, `GLOSSARY.md` and `docs/KNOWN-ISSUES.md` that cover the
   changed files. Read the changed files in full where the diff alone is unclear.

## Review on two axes

**Spec.** Does the change do what the ticket asks, all of it, and nothing outside it? Flag
missing acceptance criteria, scope creep, and behaviour that disagrees with `docs/DESIGN.md`.

**Standards.** Does the change follow `CLAUDE.md`? Check these every time.

- Time from frame timestamps, never `frame / 30` or a fixed frame rate.
- Court mapping used only for points on the floor. No hardcoded pixel thresholds.
- Nothing shown to players that reveals the score or a number derived from it (ADR 0019).
- Contract changes come with a version bump and regenerated `contracts/*.schema.json`.
  Every detection has `conf`. Files are validated at run time.
- Human corrections are patches, never overwrites.
- Each stat matches `docs/STATS.md` and has a unit test from a hand-written game log.
- A change to a model, threshold or rule has the `dink eval` table before and after in the
  PR body.
- No videos, frames, checkpoints, labels, `.env`, emails, facility names, session ids or Bunny
  ids anywhere in the diff or the PR text.
- `pathlib`, automatic device choice, nothing loaded at import time.
- Tests mirror `src/dinkdata/`, use synthetic fixtures only, and cover the new behaviour.
  No test or lint rule disabled to make a check pass.
- No code copied from the `legacy-prototype` tag or TrackNetV3.
- New dependencies, contract changes or edits in the other owner's area were agreed with
  that owner. Flag them so the author confirms it in the PR.
- Docs, comments and the PR text follow the unslop rules in `CLAUDE.md`.

Also look for plain bugs: wrong logic, off-by-one errors, unhandled empty inputs, wrong units
(feet, seconds), and tests that pass without testing anything.

## Post the findings

- Post each finding that points at a line as an inline comment with
  `mcp__github_inline_comment__create_inline_comment` (`confirmed: true`). Start it with
  **Blocking** or **Suggestion**.
- Post one top-level comment with `gh pr comment` that lists the blocking findings, then the
  suggestions, then one line on what you checked. If you found nothing, say so in one line.
- A finding is **Blocking** when it breaks a rule in `CLAUDE.md`, misses part of the ticket,
  or is a bug that would give a wrong stat, clip or file. Everything else is a
  **Suggestion**. Don't block on style that ruff already checks.
- Only flag what you can point to in this diff. Don't repeat a finding a previous review
  run posted on an unchanged line.

## Return the verdict

Return `blocking` as the number of blocking findings and `summary` as one sentence. The check
fails when `blocking` is above 0.
