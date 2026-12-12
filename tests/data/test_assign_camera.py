"""Giving one game another camera's id (issue #166), with the folder store. Synthetic ids only."""

import json

import pytest
from typer.testing import CliRunner

from dinkdata.cli import app
from dinkdata.contracts import ids
from dinkdata.contracts.catalog import CATALOG, CatalogRow
from dinkdata.court.calibration import camera_for_video
from dinkdata.data import ingest, r2
from tests.contracts.examples import example
from tests.data.test_ingest import GAME, KEY, ingest_between, save_catalog
from tests.fixtures.ffmpeg_clips import make_game_clip, needs_ffmpeg
from tests.fixtures.folder_store import FolderStore

VIDEO = "v_5eed00000000ad01"
ENTERED = "c_5eed00000000ad11"
FILMED = "c_5eed00000000ad12"
FACILITY = "f_5eed00000000ad21"


@pytest.fixture
def store(tmp_path):
    return FolderStore(tmp_path / "r2")


def row(video: str, camera: str, setup: str | None = None, **changes) -> CatalogRow:
    base = {
        "video_id": video,
        "facility_id": FACILITY,
        "camera_id": camera,
        "uploaded_at": None,
        "duration_s": 60.0,
        "fps_nominal": 30.0,
        "size_bytes": 1000,
        "setup": setup,
        "split": "dev",
        "fetched": True,
        "notes": None,
    }
    return CatalogRow.model_validate(base | changes)


ROWS = [
    row(VIDEO, ENTERED, "dtl_low"),
    row("v_5eed00000000ad02", ENTERED, "dtl_low"),
    row("v_5eed00000000ad03", FILMED, "diagonal"),
]


def rows(store: FolderStore) -> list[CatalogRow]:
    return CATALOG.rows(CATALOG.read(store.root / ingest.CATALOG_PATH))


def test_only_the_named_game_takes_the_camera_and_its_setup(store, tmp_path):
    save_catalog(store, tmp_path, ROWS)

    before, after = ingest.assign_camera(store, VIDEO, FILMED)

    assert before == ROWS[0]
    assert after == row(VIDEO, FILMED, "diagonal")
    assert rows(store) == [after, *ROWS[1:]]
    assert store.puts == [ingest.CATALOG_PATH]


def test_an_uncalibrated_camera_clears_the_old_setup(store, tmp_path):
    save_catalog(store, tmp_path, [ROWS[0], row("v_5eed00000000ad03", FILMED)])
    _, after = ingest.assign_camera(store, VIDEO, FILMED)
    assert after.setup is None


def test_assigning_twice_writes_nothing_the_second_time(store, tmp_path):
    save_catalog(store, tmp_path, ROWS)
    ingest.assign_camera(store, VIDEO, FILMED)
    store.puts.clear()
    before, after = ingest.assign_camera(store, VIDEO, FILMED)
    assert before == after
    assert store.puts == []


@pytest.mark.parametrize(
    ("video", "camera", "message"),
    [
        ("v_5eed00000000adff", FILMED, "has no v_5eed00000000adff"),
        (VIDEO, "c_5eed00000000adff", "no other game"),
        (VIDEO, "c_5eed00000000ad13", "no other game"),
    ],
    ids=["unknown video", "unknown camera", "camera at another facility"],
)
def test_a_wrong_id_changes_nothing(store, tmp_path, video, camera, message):
    elsewhere = row(
        "v_5eed00000000ad04", "c_5eed00000000ad13", facility_id="f_5eed00000000ad22", split="train"
    )
    save_catalog(store, tmp_path, [*ROWS, elsewhere])
    with pytest.raises(ValueError, match=message):
        ingest.assign_camera(store, video, camera)
    assert store.puts == []


def test_a_concurrent_catalog_write_is_kept(store, tmp_path):
    save_catalog(store, tmp_path, ROWS)
    fired = ingest_between(
        store, ingest.CATALOG_PATH, lambda: ingest.set_setup(store, FILMED, "dtl_high")
    )
    _, after = ingest.assign_camera(store, VIDEO, FILMED)
    assert fired == [ingest.CATALOG_PATH]
    assert after.setup == "dtl_high"
    assert [r.setup for r in rows(store)] == ["dtl_high", "dtl_low", "dtl_high"]


def test_a_later_calibration_of_either_camera_reaches_only_its_own_games(store, tmp_path):
    save_catalog(store, tmp_path, ROWS)
    ingest.assign_camera(store, VIDEO, FILMED)
    assert ingest.set_setup(store, ENTERED, "dtl_high") == 1
    assert [r.setup for r in rows(store)] == ["diagonal", "dtl_high", "diagonal"]
    assert ingest.set_setup(store, FILMED, "dtl_low") == 2
    assert [r.setup for r in rows(store)] == ["dtl_low", "dtl_high", "dtl_low"]


def test_camera_for_video_follows_the_assigned_camera(store, tmp_path):
    save_catalog(store, tmp_path, ROWS)
    ingest.assign_camera(store, VIDEO, FILMED)
    path = store.root / f"cameras/{ENTERED}/v1/camera.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(example("camera") | {"camera_id": ENTERED, "version": 1}))
    assert camera_for_video(store, VIDEO) is None

    path = store.root / f"cameras/{FILMED}/v1/camera.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(example("camera") | {"camera_id": FILMED, "version": 1}))
    camera = camera_for_video(store, VIDEO)
    assert camera is not None
    assert camera.camera_id == FILMED


@needs_ffmpeg
def test_later_ingests_keep_the_assigned_camera(store, tmp_path):
    """Neither another game on the court nor the same game again undoes it. The same game
    entered with another court is still an error."""
    source = make_game_clip(tmp_path / "game.mp4")
    other_court = ingest.Game("SESSION2", GAME.facility, "court1")
    same_court = ingest.Game("SESSION3", GAME.facility, GAME.court)
    videos = tmp_path / "videos"
    entered = ingest.ingest(source, GAME, KEY, store, videos, split="dev")
    filmed = ingest.ingest(source, other_court, KEY, store, videos)
    ingest.assign_camera(store, entered.video_id, filmed.camera_id)

    later = ingest.ingest(source, same_court, KEY, store, videos)
    again = ingest.ingest(source, GAME, KEY, store, videos)

    assert later.camera_id == entered.camera_id
    assert again.already_ingested
    assert again.camera_id == filmed.camera_id
    assert {r.video_id: r.camera_id for r in rows(store)} == {
        entered.video_id: filmed.camera_id,
        filmed.video_id: filmed.camera_id,
        later.video_id: entered.camera_id,
    }
    wrong = ingest.Game(GAME.session_id, GAME.facility, "court7")
    with pytest.raises(ValueError, match="another camera"):
        ingest.ingest(source, wrong, KEY, store, videos)


def test_the_command_prints_the_change(store, tmp_path, monkeypatch):
    save_catalog(store, tmp_path, ROWS)
    monkeypatch.setattr(r2, "RcloneStore", lambda: store)
    runner = CliRunner()

    result = runner.invoke(app, ["assign-camera", VIDEO, FILMED])
    assert result.exit_code == 0, result.output
    assert f"{VIDEO}: camera {ENTERED} is now {FILMED}" in result.output
    assert "dtl_low is now diagonal" in result.output

    again = runner.invoke(app, ["assign-camera", VIDEO, FILMED])
    assert again.exit_code == 0
    assert "Nothing to do" in again.output

    wrong = runner.invoke(app, ["assign-camera", ids.video_id("X", KEY), FILMED])
    assert wrong.exit_code == 1
    assert "Traceback" not in wrong.output
