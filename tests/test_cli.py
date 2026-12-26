import json
from pathlib import Path

import click
import pytest
from typer.testing import CliRunner

from dinkdata.cli import PLACEHOLDERS, app

runner = CliRunner()


def test_help_lists_every_command():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for name in [
        *PLACEHOLDERS,
        "version",
        "run",
        "studio",
        "calibrate",
        "id",
        "ingest",
        "assign-camera",
        "silver-changes",
        "highlights",
        "stats",
    ]:
        assert name in result.output


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip()


@pytest.mark.parametrize("name", sorted(PLACEHOLDERS))
def test_placeholders_say_not_built_and_fail(name):
    result = runner.invoke(app, [name])
    assert result.exit_code == 1
    assert "not built yet" in result.output


def test_studio_without_a_mode_fails():
    result = runner.invoke(app, ["studio"])
    assert result.exit_code == 1
    assert "rally mode" in result.output
    assert "events mode" in result.output
    assert "foot mode" in result.output


def test_studio_takes_one_mode_at_a_time():
    vid = "v_5eed00000000a001"
    result = runner.invoke(
        app, ["studio", "--rallies", vid, "--label", vid, "--labeller", "marti", "--local"]
    )
    assert result.exit_code == 1
    assert "Pick one mode" in result.output


def test_events_mode_without_the_video_or_r2_says_where_it_goes(tmp_path):
    vid = "v_5eed00000000a001"
    result = runner.invoke(
        app,
        ["studio", "--label", vid, "--labeller", "marti", "--videos", str(tmp_path), "--local"],
    )
    assert result.exit_code == 1
    assert f"{vid}.mp4" in result.output


def test_foot_mode_without_r2_needs_the_split(tmp_path):
    vid = "v_5eed00000000a001"
    result = runner.invoke(
        app, ["studio", "--feet", vid, "--labeller", "marti", "--videos", str(tmp_path), "--local"]
    )
    assert result.exit_code == 1
    assert "--split" in result.output


def test_foot_mode_without_the_video_or_r2_says_where_it_goes(tmp_path):
    vid = "v_5eed00000000a001"
    args = ["studio", "--feet", vid, "--labeller", "marti", "--split", "test"]
    result = runner.invoke(app, [*args, "--videos", str(tmp_path), "--local"])
    assert result.exit_code == 1
    assert f"{vid}.mp4" in result.output


def test_foot_mode_is_one_mode_too():
    vid = "v_5eed00000000a001"
    args = ["studio", "--feet", vid, "--label", vid, "--labeller", "marti", "--local"]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "Pick one mode" in result.output


def test_named_foot_mode_without_r2_needs_the_split(tmp_path):
    vid = "v_5eed00000000a001"
    args = ["studio", "--named-feet", vid, "--labeller", "marti", "--local"]
    result = runner.invoke(app, [*args, "--videos", str(tmp_path)])
    assert result.exit_code == 1
    assert "--split" in result.output


def test_named_foot_mode_without_the_video_or_r2_says_where_it_goes(tmp_path):
    vid = "v_5eed00000000a001"
    args = ["studio", "--named-feet", vid, "--labeller", "marti", "--split", "test"]
    result = runner.invoke(app, [*args, "--videos", str(tmp_path), "--local"])
    assert result.exit_code == 1
    assert f"{vid}.mp4" in result.output


def test_named_foot_mode_is_one_mode_too():
    vid = "v_5eed00000000a001"
    args = ["studio", "--named-feet", vid, "--feet", vid, "--labeller", "marti", "--local"]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "Pick one mode" in result.output


def test_studio_rejects_a_raw_id(tmp_path):
    (tmp_path / "1234.mp4").write_bytes(b"")
    result = runner.invoke(
        app, ["studio", "--rallies", "1234", "--labeller", "marti", "--videos", str(tmp_path)]
    )
    assert result.exit_code == 1
    assert "not a video id" in result.output


def test_studio_finds_the_video_by_id(tmp_path):
    result = runner.invoke(
        app,
        [
            "studio",
            "--rallies",
            "v_5eed00000000a001",
            "--labeller",
            "marti",
            "--videos",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 1
    assert "v_5eed00000000a001.mp4" in result.output


def test_upgrade_rallies_saves_a_new_version_and_keeps_the_old(tmp_path):
    from tests.contracts.test_rallies import v1_example

    folder = tmp_path / "gold-rallies" / "v_5eed00000000a001" / "marti"
    folder.mkdir(parents=True)
    old = json.dumps(v1_example())
    (folder / "v1.json").write_text(old)
    result = runner.invoke(app, ["contracts", "upgrade-rallies", "--labels", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert (folder / "v1.json").read_text() == old
    assert json.loads((folder / "v2.json").read_text())["schema"] == "dinkdata.rallies/v2"
    again = runner.invoke(app, ["contracts", "upgrade-rallies", "--labels", str(tmp_path)])
    assert "Upgraded 0 file(s)." in again.output


def test_studio_errors_go_to_stderr(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_uvicorn(name, *args, **kwargs):
        if name == "uvicorn":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_uvicorn)
    result = runner.invoke(
        app, ["studio", "--rallies", "v_5eed00000000a001", "--labeller", "marti", "--local"]
    )
    assert result.exit_code == 1
    assert "extras" in result.stderr
    assert "extras" not in result.stdout


def test_calibrate_help_runs():
    result = runner.invoke(app, ["calibrate", "--help"])
    assert result.exit_code == 0
    # Rich colours help under GitHub Actions, and its codes split option names.
    text = click.unstyle(result.output)
    assert "camera_id" in text
    assert "--video" in text


def test_calibrate_with_r2_off_needs_a_video(tmp_path):
    result = runner.invoke(
        app, ["calibrate", "c_5eed00000000ca01", "--labeller", "robby", "--local"]
    )
    assert result.exit_code == 1
    assert "--video" in result.output


def test_calibrate_with_r2_off_says_where_the_video_goes(tmp_path):
    result = runner.invoke(
        app,
        [
            "calibrate",
            "c_5eed00000000ca01",
            "--video",
            "v_5eed00000000ca11",
            "--labeller",
            "robby",
            "--videos",
            str(tmp_path),
            "--local",
        ],
    )
    assert result.exit_code == 1
    assert "v_5eed00000000ca11.mp4" in result.output


def test_calibrate_local_never_saves_into_a_copy_of_r2():
    for cameras in (
        "data/cameras",
        "./data/cameras/",
        str(Path("data/cameras").resolve()),
        "data/r2/cameras",
    ):
        result = runner.invoke(
            app,
            [
                "calibrate",
                "c_5eed00000000ca01",
                "--video",
                "v_5eed00000000ca11",
                "--labeller",
                "robby",
                "--cameras",
                cameras,
                "--local",
            ],
        )
        assert result.exit_code == 1
        assert "data/cameras-local" in click.unstyle(result.output)


def test_calibrate_local_saves_to_cameras_local_by_default(tmp_path):
    result = runner.invoke(
        app,
        [
            "calibrate",
            "c_5eed00000000ca01",
            "--video",
            "v_5eed00000000ca11",
            "--labeller",
            "robby",
            "--videos",
            str(tmp_path),
            "--local",
        ],
    )
    assert result.exit_code == 1  # no video in tmp_path
    assert "saves go to data/cameras-local" in result.output


def test_calibrate_without_r2_needs_local(tmp_path):
    result = runner.invoke(
        app,
        ["calibrate", "c_5eed00000000ca01", "--video", "v_5eed00000000ca11", "--labeller", "robby"],
        env={"RCLONE_CONFIG_R2_TYPE": ""},
    )
    assert result.exit_code == 1
    assert "--local" in result.output


def test_calibrate_from_a_missing_version_is_a_clear_error(tmp_path):
    result = runner.invoke(
        app,
        [
            "calibrate",
            "c_5eed00000000ca01",
            "--labeller",
            "robby",
            "--cameras",
            str(tmp_path / "cameras"),
            "--local",
            "--from",
            "v2",
        ],
    )
    assert result.exit_code == 1
    assert "c_5eed00000000ca01 has no saved v2" in result.output


def test_calibrate_from_needs_a_version_number(tmp_path):
    result = runner.invoke(
        app,
        ["calibrate", "c_5eed00000000ca01", "--labeller", "robby", "--local", "--from", "latest"],
    )
    assert result.exit_code == 1
    assert "v<n>" in result.output


SILVER = ["studio", "--label", "v_5eed00000000a001", "--silver", "--labeller", "robby", "--local"]


def test_silver_without_r2_needs_the_split(tmp_path):
    result = runner.invoke(app, [*SILVER, "--videos", str(tmp_path)])
    assert result.exit_code == 1
    assert "--split" in result.output


@pytest.mark.parametrize("split", ["dev", "test"])
def test_silver_refuses_a_dev_or_test_game_before_it_looks_for_the_video(tmp_path, split):
    result = runner.invoke(app, [*SILVER, "--split", split, "--videos", str(tmp_path)])
    assert result.exit_code == 1
    assert "train games only" in result.output


def test_silver_on_a_train_game_goes_on_to_the_video(tmp_path):
    result = runner.invoke(app, [*SILVER, "--split", "train", "--videos", str(tmp_path)])
    assert result.exit_code == 1
    assert "v_5eed00000000a001.mp4" in result.output


@pytest.mark.parametrize("mode", ["--rallies", "--feet", "--named-feet"])
def test_silver_needs_events_mode(mode):
    args = ["studio", mode, "v_5eed00000000a001", "--silver", "--labeller", "robby", "--local"]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "--silver goes with --label" in result.output
