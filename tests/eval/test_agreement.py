"""`dink eval agreement` end to end over a synthetic two-labeller video. Runs in `make test`.

V1 has two games of full-event gold from robby and from marti. Marti's first game misses one
hit, names the wrong hitter of another and puts a bounce 2 ft away. Marti hasn't finished the
second game, so agreement leaves it out. The foot-click tests add clicks from both.
"""

import numpy as np
import pytest
from typer.testing import CliRunner

from dinkdata.cli import app
from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.eval_rows import from_csv, to_csv
from dinkdata.contracts.feet import FootLabelRow
from dinkdata.contracts.game_log import EventLog
from dinkdata.court.floor import court_to_image
from dinkdata.data.folder import FolderStore
from tests.contracts.examples import example
from tests.eval.bucket import C1, V1, V2, Bucket
from tests.eval.event_logs import edited, reviewed, studio_gold, team_swapped
from tests.stats.logs import bounce, game_log, hit, net, rally

runner = CliRunner()

RALLY = rally(hit("p1", 1), bounce(5, 8), hit("p3", 2), bounce(5, 36), hit("p1", 3), net(),
              end="net", winner="B")  # fmt: skip
TRUTH = game_log([RALLY, RALLY], [RALLY])
MARTI = edited(TRUTH, {"e5": {"player": "p2"}, "e2": {"court_xy": [5, 10]}}, drop=["e1"])
CSV = f"eval/agreement/{V1}.csv"


def write_gold(bucket: Bucket, labeller: str, log: EventLog, unreviewed: tuple[str, ...]) -> None:
    cam = CameraCalibration.model_validate(example("camera"))
    gold = reviewed(studio_gold(log, cam), but=unreviewed)
    data = gold.model_dump(mode="json", by_alias=True)
    data["video"] |= {"id": V1, "frames": f"videos/{V1}.frames.parquet"}
    bucket.write_json(f"labels/gold-events/{V1}/{labeller}/v1.json", data)


@pytest.fixture
def bucket(tmp_path) -> Bucket:
    b = Bucket(tmp_path / "bucket")
    b.video(V1, C1, "dtl_low", "dev")
    b.camera(C1, 2, "dtl_low", 2.0)
    write_gold(b, "robby", TRUTH, ())
    write_gold(b, "marti", MARTI, ("g2_r1",))
    return b


def agreement(bucket: Bucket, video_id: str = V1, *labellers: str):
    return runner.invoke(
        app,
        [
            "eval",
            "agreement",
            video_id,
            "--labellers",
            *(labellers or ("robby", "marti")),
            "--folder",
            str(bucket.store.root),
        ],
        catch_exceptions=False,
    )


def test_agreement_scores_one_labeller_against_the_other(bucket):
    result = agreement(bucket)
    assert result.exit_code == 0, result.output
    assert result.output.startswith(f"### Agreement on {V1}: marti against robby\n")
    assert "| events | hit_recall | 0.833 (0.833 to 0.833), n=6 |" in result.output
    assert "| events | hit_precision | 1 (1 to 1), n=5 |" in result.output
    assert "| attribution | hitter_accuracy | 0.8 (0.8 to 0.8), n=5 |" in result.output
    assert "| bounces | position_error_ft | 0.5 (0.5 to 0.5), n=4 |" in result.output
    assert "| events | hit_f1 | 0.909 (0.909 to 0.909), n=6 |" in result.output
    assert "| stats | net_errors_off_by_1 | 1 (1 to 1), n=4 |" in result.output
    assert "| stats | winners_off_by_1 | 1 (1 to 1), n=4 |" in result.output
    assert "| rallies | start_and_end_within_0_5s | 1 (1 to 1), n=2 |" in result.output
    assert "| rally_winners | accuracy | 1 (1 to 1), n=2 |" in result.output
    assert "baseline" not in result.output
    assert f"- {V1} robby v1 gold-events" not in result.output
    assert f"- {V1} gold-events robby v1\n- {V1} run-gold-events marti v1\n" in result.output
    left_out = f"- {V1} g2 of robby: left out, because marti hasn't finished its event gold."
    assert left_out in result.output
    assert f"mapped with {C1} v2, the latest calibration" in result.output


def test_two_labellers_who_name_the_teams_the_other_way_round_disagree(bucket):
    # A run would be scored after a swap. Labellers follow one naming rule, so this is a mistake
    # to see.
    write_gold(bucket, "marti", team_swapped(TRUTH), ())
    result = agreement(bucket)
    assert result.exit_code == 0, result.output
    assert "| attribution | hitter_accuracy | 0 (0 to 0), n=9 |" in result.output
    assert "| rally_winners | accuracy | 0 (0 to 0), n=3 |" in result.output
    assert "swapped" not in result.output


def test_agreement_appends_to_its_csv_with_the_conditional_write(bucket, monkeypatch):
    first = agreement(bucket)
    assert first.exit_code == 0, first.output
    rows = from_csv((bucket.store.root / CSV).read_text())
    assert f"Appended {len(rows)} rows to {bucket.store.root / CSV}" in first.output
    assert {(r.run_id, r.split) for r in rows} == {("agreement", "dev")}
    f1 = [(r.setup, r.value, r.n) for r in rows if (r.stage, r.metric) == ("events", "hit_f1")]
    assert f1 == [("all", pytest.approx(10 / 11), 6), ("dtl_low", pytest.approx(10 / 11), 6)]
    assert {r.gold_versions for r in rows} == {
        f"{V1} gold-events robby v1; {V1} run-gold-events marti v1"
    }
    raced: list[str] = []
    put_if = FolderStore.put_if

    def other_writer_first(self, local, path, etag):
        if not raced:
            raced.append(path)
            other = bucket.store.root / "other.csv"
            other.write_text(to_csv([*rows, rows[0]]))
            assert put_if(self, other, path, etag)
        return put_if(self, local, path, etag)

    monkeypatch.setattr(FolderStore, "put_if", other_writer_first)
    assert agreement(bucket).exit_code == 0
    assert raced == [CSV]
    assert len(from_csv((bucket.store.root / CSV).read_text())) == 2 * len(rows) + 1


@pytest.mark.parametrize(("start_t", "used"), [(10.0, True), (20.0, False)])
def test_gold_versions_names_rally_gold_only_when_a_scored_game_overlaps_it(bucket, start_t, used):
    """Robby's rally gold game starts inside the scored g1, or with g2, which marti left open."""
    rallies = example("rallies") | {"video_id": V1, "labeller": "robby"}
    rallies["games"][0]["start_t"] = start_t
    bucket.write_json(f"labels/gold-rallies/{V1}/robby/v1.json", rallies)
    result = agreement(bucket)
    assert result.exit_code == 0, result.output
    rows = from_csv((bucket.store.root / CSV).read_text())
    named = f"{V1} gold-rallies robby v1; " if used else ""
    assert {r.gold_versions for r in rows} == {
        f"{V1} gold-events robby v1; {named}{V1} run-gold-events marti v1"
    }


@pytest.mark.parametrize("labellers", [("robby", "lee"), ("lee", "marti")])
def test_a_video_without_both_labellers_is_refused(bucket, labellers):
    result = agreement(bucket, V1, *labellers)
    assert result.exit_code == 1
    assert f"{V1} has no full-event gold from lee." in result.output
    assert not (bucket.store.root / "eval").exists()


def test_the_same_labeller_twice_is_refused(bucket):
    result = agreement(bucket, V1, "robby", "robby")
    assert result.exit_code == 1
    assert "two different handles" in result.output


def test_a_video_with_no_game_both_finished_is_refused(bucket):
    write_gold(bucket, "marti", MARTI, ("g1_r1", "g2_r1"))
    result = agreement(bucket)
    assert result.exit_code == 1
    assert "no game that both robby and marti finished" in result.output


def test_a_video_outside_the_catalog_or_on_train_is_refused(bucket):
    missing = agreement(bucket, V2)
    assert missing.exit_code == 1
    assert "has no " + V2 in missing.output
    bucket.video(V2, C1, "dtl_low", "train")
    result = agreement(bucket, V2)
    assert result.exit_code == 1
    assert "never train" in result.output


def test_options_before_the_subcommand_are_refused(bucket):
    folder = str(bucket.store.root)
    args = ["eval", "--folder", folder, "agreement", V1, "--labellers", "robby", "marti"]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "Put the options after `agreement`" in result.output
    assert not (bucket.store.root / "eval").exists()


def test_a_camera_without_a_calibration_is_named_as_the_cause(bucket):
    (bucket.store.root / f"cameras/{C1}/v2/camera.json").unlink()
    result = agreement(bucket)
    assert result.exit_code == 0, result.output
    assert "- bounces position_error_ft: the video's camera has no calibration\n" in result.output
    note = f"- {V1}'s camera {C1} has no calibration. The bounce position, in/out and close-call"
    assert note in result.output
    assert "events.json" not in result.output
    assert "| events | hit_recall | 0.833 (0.833 to 0.833), n=6 |" in result.output


def foot_clicks(bucket: Bucket, video_id: str, labeller: str, shift_ft: float) -> None:
    """Frame 50 with 3 feet and a hidden player, and frame 60 with only 1 entry. Every foot
    moves `shift_ft` toward the net, as the camera both labellers clicked on sees it."""
    cam = CameraCalibration.model_validate(example("camera"))
    size = (cam.image_size.width, cam.image_size.height)
    points = [(5.0, 43.0 - shift_ft), (15.0, 43.0 - shift_ft), (5.0, 1.0 + shift_ft)]
    pixels = court_to_image(cam, np.array(points), video_size=size).tolist()
    rows = [
        FootLabelRow(frame=50, t=0.5, x=x, y=y, status="visible", split="dev") for x, y in pixels
    ]
    rows.append(FootLabelRow(frame=50, t=0.5, x=None, y=None, status="hidden", split="dev"))
    x, y = pixels[0]
    rows.append(FootLabelRow(frame=60, t=0.6, x=x, y=y, status="visible", split="dev"))
    bucket.foot_labels(video_id, labeller, 1, "dev", rows)


def test_foot_clicks_from_both_give_the_click_agreement_row(bucket):
    foot_clicks(bucket, V1, "robby", 0)
    foot_clicks(bucket, V1, "marti", 3)
    result = agreement(bucket)
    assert result.exit_code == 0, result.output
    assert "| players | foot_click_agreement_ft | 3 (3 to 3), n=3 |" in result.output
    assert f"- {V1} feet robby v1\n" in result.output
    assert f"- {V1} run-feet marti v1\n" in result.output


def test_foot_clicks_alone_are_enough_for_agreement(bucket):
    bucket.video(V2, C1, "dtl_low", "dev")
    foot_clicks(bucket, V2, "robby", 0)
    foot_clicks(bucket, V2, "marti", 2)
    result = agreement(bucket, V2)
    assert result.exit_code == 0, result.output
    assert result.output.startswith(f"### Agreement on {V2}: marti against robby\n")
    rows = from_csv((bucket.store.root / f"eval/agreement/{V2}.csv").read_text())
    assert [(r.stage, r.metric, r.setup, r.n) for r in rows] == [
        ("players", "foot_click_agreement_ft", "all", 3),
        ("players", "foot_click_agreement_ft", "dtl_low", 3),
    ]
    assert rows[0].value == pytest.approx(2)


def test_foot_click_agreement_needs_a_calibration(bucket):
    (bucket.store.root / f"cameras/{C1}/v2/camera.json").unlink()
    bucket.video(V2, C1, "dtl_low", "dev")
    foot_clicks(bucket, V2, "robby", 0)
    foot_clicks(bucket, V2, "marti", 2)
    result = agreement(bucket, V2)
    assert result.exit_code == 0, result.output
    assert "- players foot_click_agreement_ft: the video's camera has no calibration" in (
        result.output
    )
