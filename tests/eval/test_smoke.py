"""`dink eval` end to end over a synthetic bucket in a temp folder. Runs in `make test`.

Two dev videos on two camera setups, a test video in the run that eval skips, ball labels from
the wrong split, two rally labellers for one video, an unfinished gold game, foot clicks and
named foot clicks. Later metric tickets add their faults to this bucket and their rows to the
expected table. The run has players.parquet and highlights.json on both dev videos, and the
not-run test removes them.
"""

import re

import pytest
from typer.testing import CliRunner

from dinkdata.cli import app
from dinkdata.contracts.eval_rows import from_csv
from dinkdata.contracts.game_log import EventLog
from dinkdata.stats.compute import compute_stats
from tests.eval import smoke_ball
from tests.eval.bucket import C1, C2, C3, RUN, V1, V2, V3, V4, V5, Bucket, events
from tests.eval.event_faults import EVENT_ROWS, EVENT_TABLE, add_event_faults
from tests.eval.foot_faults import FOOT_REASONS, FOOT_ROWS, FOOT_TABLE, add_foot_faults
from tests.eval.gpu_seconds import GPU_ROWS, GPU_TABLE, add_gpu_seconds
from tests.eval.highlight_faults import (
    HIGHLIGHT_NOTE,
    HIGHLIGHT_REASONS,
    HIGHLIGHT_ROWS,
    HIGHLIGHT_TABLE,
    add_highlight_faults,
)
from tests.eval.marker_faults import MARKER_ROWS, MARKER_TABLE, add_marker_faults
from tests.eval.player_faults import PLAYER_REASONS, PLAYER_ROWS, PLAYER_TABLE, add_player_faults
from tests.eval.rally_faults import RALLY_NOTE, RALLY_ROWS, RALLY_TABLE, add_rally_faults
from tests.eval.stat_faults import STAT_ROWS, STAT_TABLE, add_stat_faults
from tests.eval.winner_faults import (
    GAME_NOTES,
    GAME_ROWS,
    WINNER_REASONS,
    WINNER_ROWS,
    WINNER_TABLE,
    add_winner_faults,
)

runner = CliRunner()

BASELINE_NOTE = (
    "The baseline medians come from 2 dev gold games in 2 recordings. "
    "Each game's median leaves out its own recording."
)
UNFINISHED_NOTE = (
    f"{V1} g3 has unfinished event gold. "
    "The event, attribution, bounce, stat, baseline and coverage rows leave it out."
)
REVIEW_REASON = "no calibration the run names has a clicks.json the solver can refit"
REVIEW_REASONS = (
    f"- calibration review_error_px: {REVIEW_REASON}\n"
    f"- calibration flagged_for_review: {REVIEW_REASON}\n"
)
REVIEW_NOTES = (
    f"- {C1} v2 has no clicks.json, so the review rows leave it out.\n"
    f"- {C2} v1 has no clicks.json, so the review rows leave it out.\n"
)
TABLE = f"""\
### Eval of run {RUN} on dev

| Stage | Metric | all | dtl_low | diagonal |
|---|---|---|---|---|
| calibration | held_back_error_px | 2.5 (2 to 3), n=2 | 2 (2 to 2), n=1 | 3 (3 to 3), n=1 |
| calibration | review_error_px | not measured |  |  |
| calibration | flagged_for_review | not measured |  |  |
{smoke_ball.TABLE}{EVENT_TABLE}{STAT_TABLE}{RALLY_TABLE}{WINNER_TABLE}\
{PLAYER_TABLE}{FOOT_TABLE}{HIGHLIGHT_TABLE}{MARKER_TABLE}\
{GPU_TABLE}
Not measured or not run:
{REVIEW_REASONS}{smoke_ball.REASONS}{WINNER_REASONS}{PLAYER_REASONS}{FOOT_REASONS}\
{HIGHLIGHT_REASONS}
Gold versions:
- {V1} gold-events robby v2
- {V1} feet marti v1
- {V1} named_feet marti v1
- {V2} gold-events robby v1
- {V2} gold-rallies marti v1
- {V2} ball robby v1
- {V2} feet marti v1
- {V2} named_feet marti v1
- {V4} ball robby v1

Notes:
- Skipped {V3}: it is in the test split, not dev.
- {UNFINISHED_NOTE}
- Skipped labels/ball/{V1}/robby/v1.parquet: its rows are in the train split, not dev.
- {V2} gold-rallies: used marti, the gold owner, of marti, robby.
{REVIEW_NOTES}{smoke_ball.NOTES}- {RALLY_NOTE}
{GAME_NOTES}- {HIGHLIGHT_NOTE}
- {BASELINE_NOTE}
"""

GOLD = (
    f"{V1} gold-events robby v2; {V1} feet marti v1; {V1} named_feet marti v1; "
    f"{V2} gold-events robby v1; {V2} gold-rallies marti v1; {V2} ball robby v1; "
    f"{V2} feet marti v1; {V2} named_feet marti v1; {V4} ball robby v1"
)
ROBBY_GOLD = (
    f"{V1} gold-events robby v2; {V2} gold-events robby v1; {V2} gold-rallies robby v1; "
    f"{V2} ball robby v1; {V4} ball robby v1"
)
"""With --gold-labeller robby: his rally gold, and no foot clicks or named foot clicks, which
only Marti made."""
CSV_ROWS = [
    ("all", "calibration", "held_back_error_px", 2.5, 2.0, 3.0, 2, "ok", None),
    ("dtl_low", "calibration", "held_back_error_px", 2.0, 2.0, 2.0, 1, "ok", None),
    ("diagonal", "calibration", "held_back_error_px", 3.0, 3.0, 3.0, 1, "ok", None),
    ("all", "calibration", "review_error_px", None, None, None, 0, "not_measured", REVIEW_REASON),
    (
        "all",
        "calibration",
        "flagged_for_review",
        None,
        None,
        None,
        0,
        "not_measured",
        REVIEW_REASON,
    ),
    *smoke_ball.CSV_ROWS,
    *EVENT_ROWS,
    *STAT_ROWS,
    *RALLY_ROWS,
    *WINNER_ROWS,
    *GAME_ROWS,
    *PLAYER_ROWS,
    *FOOT_ROWS,
    *HIGHLIGHT_ROWS,
    *MARKER_ROWS,
    *GPU_ROWS,
]


@pytest.fixture
def bucket(tmp_path) -> Bucket:
    b = Bucket(tmp_path / "bucket")
    b.video(V1, C1, "dtl_low", "dev")
    b.video(V2, C2, "diagonal", "dev")
    b.video(V3, C1, "dtl_low", "test")
    b.camera(C1, 2, "dtl_low", 2.0)
    b.camera(C2, 1, "diagonal", 3.0)
    for video_id, camera in ((V1, (C1, 2)), (V2, (C2, 1)), (V3, (C1, 2))):
        b.run_events(video_id, camera)
    b.gold_events(V1, "robby", 1)
    b.gold_events(V1, "robby", 2)
    b.gold_rallies(V2, "robby", 1)
    b.gold_rallies(V2, "marti", 1)
    b.ball_labels(V1, "robby", 1, "train")
    smoke_ball.add_ball(b)
    add_event_faults(b)
    add_rally_faults(b)
    add_winner_faults(b)
    add_stat_faults(b)
    add_player_faults(b)
    add_foot_faults(b)
    add_highlight_faults(b)
    add_marker_faults(b)
    add_gpu_seconds(b)
    return b


def run_eval(bucket: Bucket, *args: str):
    return runner.invoke(
        app,
        ["eval", "--run", RUN, "--folder", str(bucket.store.root), *args],
        catch_exceptions=False,
    )


def test_eval_prints_the_table_and_appends_the_csv(bucket):
    result = run_eval(bucket, "--split", "dev")
    assert result.exit_code == 0, result.output
    local = bucket.store.root / "eval" / f"{RUN}.csv"
    appended = f"Appended {len(CSV_ROWS)} rows to {local} on this machine. It isn't in R2."
    assert result.output == f"{TABLE}\n{appended}\n"
    rows = from_csv((bucket.store.root / f"eval/{RUN}.csv").read_text())
    got = [(r.setup, r.stage, r.metric, r.value, r.lo, r.hi, r.n, r.status, r.reason) for r in rows]
    assert got == [pytest.approx(row) if row[3] is not None else row for row in CSV_ROWS]
    assert {(r.run_id, r.split, r.gold_versions) for r in rows} == {(RUN, "dev", GOLD)}
    assert all(re.fullmatch(r"[0-9a-f]{7,40}(-dirty)?|unknown", r.eval_commit) for r in rows)
    assert len({r.evaluated_at for r in rows}) == 1


def test_silver_labels_and_drafts_change_no_row(bucket):
    """Silver labels train (ADR 0022), so eval must never score them. They are here on a dev
    game with gold, on dev games without event gold and on a train game."""

    def scored() -> tuple[str, list]:
        result = run_eval(bucket, "--split", "dev")
        assert result.exit_code == 0, result.output
        rows = from_csv((bucket.store.root / f"eval/{RUN}.csv").read_text())[-len(CSV_ROWS) :]
        return result.output, [r.model_copy(update={"evaluated_at": None}) for r in rows]

    train = "v_5eed00000000e1aa"
    bucket.video(train, C3, "dtl_high", "train")
    before = scored()
    for video_id in (V1, V2, V4, train):
        bucket.silver(video_id, version=9)
    assert scored() == before


def test_a_second_eval_appends(bucket):
    run_eval(bucket, "--split", "dev")
    run_eval(bucket, "--split", "dev", "--gold-labeller", "robby")
    rows = from_csv((bucket.store.root / f"eval/{RUN}.csv").read_text())
    second = rows[len(CSV_ROWS) :]
    # Robby has no foot clicks, so the 18 foot rows become 6 not-measured ones, and no named
    # foot clicks, so the 6 marker rows become 2.
    assert len(second) == len(CSV_ROWS) - len(FOOT_ROWS) + 6 - len(MARKER_ROWS) + 2
    foot = [(r.setup, r.status, r.reason) for r in second if r.metric.startswith("foot_")]
    assert foot == [("all", "not_measured", "no video of the split has foot clicks")] * 6
    marker = [(r.setup, r.status, r.reason) for r in second if r.metric.startswith("marker_")]
    assert marker == [("all", "not_measured", "no video of the split has named foot clicks")] * 2
    assert rows[-1].gold_versions == ROBBY_GOLD


def test_a_per_kind_gold_labeller_changes_only_that_kind(bucket):
    result = run_eval(bucket, "--split", "dev", "--gold-labeller", "gold-rallies=robby")
    assert result.exit_code == 0, result.output
    rows = from_csv((bucket.store.root / f"eval/{RUN}.csv").read_text())
    assert rows[-1].gold_versions == GOLD.replace("gold-rallies marti", "gold-rallies robby")


@pytest.mark.parametrize(
    "values",
    [
        ["robby", "gold-rallies=marti"],
        ["gold-rallies=marti", "robby"],
    ],
)
def test_a_per_kind_gold_labeller_wins_over_a_bare_handle_in_either_order(bucket, values):
    args = [arg for value in values for arg in ("--gold-labeller", value)]
    result = run_eval(bucket, "--split", "dev", *args)
    assert result.exit_code == 0, result.output
    rows = from_csv((bucket.store.root / f"eval/{RUN}.csv").read_text())
    assert rows[-1].gold_versions == ROBBY_GOLD.replace("gold-rallies robby", "gold-rallies marti")


@pytest.mark.parametrize(
    "value", ["events=robby", "gold-events=", "=robby", "gold-events=Robby", "robby marti"]
)
def test_a_malformed_gold_labeller_is_refused(bucket, value):
    result = runner.invoke(
        app,
        [
            "eval",
            "--run",
            RUN,
            "--folder",
            str(bucket.store.root),
            "--split",
            "dev",
            "--gold-labeller",
            value,
        ],
    )
    assert result.exit_code == 1
    assert "--gold-labeller" in result.output
    assert not (bucket.store.root / f"eval/{RUN}.csv").exists()


def test_a_run_without_events_gives_not_run(bucket):
    for video_id in (V1, V2, V3):
        for name in ("events.json", "stats.json", "highlights.json"):
            (bucket.store.root / f"runs/{RUN}/{video_id}/{name}").unlink(missing_ok=True)
        bucket.write_json(f"runs/{RUN}/{video_id}/stats.json.tmp", {})
    result = run_eval(bucket, "--split", "dev")
    assert result.exit_code == 0, result.output
    assert "| calibration | held_back_error_px | not run |" in result.output
    assert "| events | hit_recall | not run |" in result.output
    assert "| coverage | net_errors | not run |" in result.output
    assert "| rallies | missed_rallies | not run |" in result.output
    assert "| serve_states | team_accuracy | not run |" in result.output
    assert "| players | partner_identity_near | not run |" in result.output
    assert "- players partner_identity_near: the run has no events.json" in result.output
    assert "- highlights clips_with_whole_rally: the run has no highlights.json" in result.output


def test_a_run_without_players_or_highlights_gives_not_run(bucket):
    for video_id in (V1, V2):
        for name in ("players.parquet", "highlights.json"):
            (bucket.store.root / f"runs/{RUN}/{video_id}/{name}").unlink()
    result = run_eval(bucket, "--split", "dev")
    assert result.exit_code == 0, result.output
    for stage, metric in [
        ("players", "partner_identity_near"),
        ("players", "partner_identity_far"),
        ("highlights", "clips_with_whole_rally"),
        ("highlights", "outside_gold_games"),
        ("highlights", "marker_on_right_player"),
    ]:
        assert f"| {stage} | {metric} | not run |  |  |" in result.output
    assert "- highlights marker_on_right_player: the run has no players.parquet" in result.output
    assert "- players partner_identity_far: the run has no players.parquet" in result.output
    assert "- highlights outside_gold_games: the run has no highlights.json" in result.output
    assert "players.parquet in the run" not in result.output
    assert "highlights.json in the run" not in result.output


def test_a_gold_video_the_run_skipped_is_all_missed_and_listed(bucket):
    for name in ("events.json", "stats.json", "highlights.json"):
        (bucket.store.root / f"runs/{RUN}/{V2}/{name}").unlink()
    result = run_eval(bucket, "--split", "dev")
    assert result.exit_code == 0, result.output
    assert "| 0.667 (0.667 to 0.667), n=6 | 0 (0 to 0), n=6 |" in result.output
    assert f"- {V2} has event gold but no events.json in the run. " in result.output
    assert "| 1 (1 to 1), n=4 | 0 (0 to 0), n=4 |" in result.output
    assert f"- {V2} has event gold but no stats.json in the run. " in result.output
    assert f"- {V2} has rally gold but no events.json in the run. " in result.output
    assert "| rallies | start_and_end_within_0_5s | 0.143 (0 to 0.5), n=7 |" in result.output
    half = "0.5 (0.5 to 0.5), n=2 | 0.5 (0.5 to 0.5), n=2 | not measured |"
    server = f"| serve_states | server_accuracy | {half}"
    assert server in result.output
    near = f"| players | partner_identity_near | {half}"
    assert near in result.output
    clips = "| highlights | clips_with_whole_rally | 1 (1 to 1), n=2 | 1 (1 to 1), n=2 |"
    assert clips in result.output
    assert (
        f"- {V2} has gold games but no highlights.json in the run, so it has no " in result.output
    )


def test_scoring_test_takes_the_baseline_from_dev_gold(bucket):
    bucket.gold_events(V3, "robby", 1)
    data = events(V3, (C1, 2))
    # With an unknown end or an unknown hitter in its 2 rallies, no count would ship.
    first, second = data["games"][0]["rallies"]
    first["end_reason"] = "fault"
    second["events"][3]["player"] = "p1"
    log = EventLog.model_validate(data)
    stats = compute_stats(log, RUN).model_dump(mode="json", by_alias=True)
    bucket.write_json(f"runs/{RUN}/{V3}/stats.json", stats)
    result = run_eval(bucket, "--split", "test")
    assert result.exit_code == 0, result.output
    assert "| stats | serve_faults_baseline_off_by_1 | 1 (1 to 1), n=4 |" in result.output
    assert f"- {V1} baseline-gold-events robby v2" in result.output
    assert f"- {UNFINISHED_NOTE}" in result.output
    assert "medians come from 2 dev gold games in 2 recordings." in result.output


def test_train_is_refused(bucket):
    result = run_eval(bucket, "--split", "train")
    assert result.exit_code == 1
    assert "never train" in result.output
    assert not (bucket.store.root / "eval").exists()


def test_an_invalid_file_stops_with_its_path(bucket):
    bucket.write_json(f"runs/{RUN}/{V1}/events.json", {"schema": "dinkdata.events/v3"})
    result = run_eval(bucket, "--split", "dev")
    assert result.exit_code == 1
    assert f"runs/{RUN}/{V1}/events.json: " in result.output
    assert not (bucket.store.root / "eval").exists()


def test_a_missing_folder_says_how_to_read_r2(tmp_path):
    result = runner.invoke(
        app, ["eval", "--run", RUN, "--split", "dev", "--folder", str(tmp_path / "nope")]
    )
    assert result.exit_code == 1
    assert "--r2" in result.output


def test_eval_commit_marks_a_dirty_tree(monkeypatch):
    import dinkdata.run.commit as commit

    answers = {
        ("git", "rev-parse", "--short", "HEAD"): "abc1234\n",
        ("git", "status", "--porcelain", "--untracked-files=no"): " M src/x.py\n",
    }

    class Done:
        def __init__(self, out):
            self.stdout, self.returncode = out, 0

    monkeypatch.setattr(commit.subprocess, "run", lambda args, **_: Done(answers[tuple(args)]))
    assert commit.git_commit() == "abc1234-dirty"
    answers[("git", "status", "--porcelain", "--untracked-files=no")] = ""
    assert commit.git_commit() == "abc1234"


def test_a_ball_video_without_a_calibration_is_left_out_with_a_note(bucket):
    bucket.video(V5, C3, None, "dev")
    bucket.ball_labels(V5, "robby", 1, "dev")
    bucket.run_ball(V5, [smoke_ball.prediction(0, 0.0)])
    result = run_eval(bucket, "--split", "dev")
    assert result.exit_code == 0, result.output
    assert smoke_ball.TABLE in result.output
    assert f"- Left {V5} out of the ball rows: its camera has no calibration" in result.output
