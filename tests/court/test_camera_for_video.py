"""camera_for_video finds a video's latest calibration through a bucket store."""

import json
from pathlib import Path

import pytest

from dinkdata.contracts.catalog import CATALOG, CatalogRow
from dinkdata.court.calibration import (
    CalibrationFileError,
    CatalogError,
    camera_for_video,
    latest_calibration,
)
from dinkdata.data.folder import FolderStore
from dinkdata.data.ingest import CATALOG_PATH
from tests.contracts.examples import example

VIDEO = "v_5eed00000000e201"
CAMERA = "c_5eed00000000c201"
UNCALIBRATED_VIDEO = "v_5eed00000000e202"
UNCALIBRATED_CAMERA = "c_5eed00000000c202"


def write_json(store: FolderStore, path: str, data: object) -> None:
    target = store.root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data))


def save_camera(store: FolderStore, camera_id: str, version: int) -> None:
    data = example("camera") | {"camera_id": camera_id, "version": version}
    write_json(store, f"cameras/{camera_id}/v{version}/camera.json", data)


@pytest.fixture
def store(tmp_path: Path) -> FolderStore:
    store = FolderStore(tmp_path)
    rows = [
        CatalogRow.model_validate(example("catalog")[0] | {"video_id": v, "camera_id": c})
        for v, c in ((VIDEO, CAMERA), (UNCALIBRATED_VIDEO, UNCALIBRATED_CAMERA))
    ]
    path = tmp_path / CATALOG_PATH
    path.parent.mkdir(parents=True)
    CATALOG.write(CATALOG.table(rows), path)
    return store


def test_the_latest_of_two_calibrations(store):
    save_camera(store, CAMERA, 2)
    save_camera(store, CAMERA, 10)
    write_json(store, f"cameras/{CAMERA}/v11/clicks.json", {})
    camera = camera_for_video(store, VIDEO)
    assert camera is not None
    assert (camera.camera_id, camera.version) == (CAMERA, 10)


def test_an_uncalibrated_camera_gives_none(store):
    save_camera(store, CAMERA, 1)
    assert camera_for_video(store, UNCALIBRATED_VIDEO) is None


def test_a_video_missing_from_the_catalog_raises(store):
    missing = "v_5eed00000000e2ff"
    with pytest.raises(CatalogError, match=f"{CATALOG_PATH} has no {missing}"):
        camera_for_video(store, missing)


def test_a_bucket_without_a_catalog_raises(tmp_path):
    with pytest.raises(CatalogError, match="the bucket has no catalog"):
        camera_for_video(FolderStore(tmp_path), VIDEO)


def test_an_invalid_calibration_raises_with_its_path(store):
    write_json(store, f"cameras/{CAMERA}/v3/camera.json", {})
    with pytest.raises(CalibrationFileError, match=f"cameras/{CAMERA}/v3/camera.json: ") as info:
        latest_calibration(store, CAMERA)
    assert info.value.path == f"cameras/{CAMERA}/v3/camera.json"


def test_a_calibration_in_the_wrong_folder_raises(store):
    data = example("camera") | {"camera_id": UNCALIBRATED_CAMERA, "version": 3}
    write_json(store, f"cameras/{CAMERA}/v3/camera.json", data)
    with pytest.raises(CalibrationFileError) as info:
        latest_calibration(store, CAMERA)
    assert str(info.value) == f"cameras/{CAMERA}/v3/camera.json: is {UNCALIBRATED_CAMERA} v3"


def test_an_invalid_catalog_raises_with_its_path(tmp_path):
    store = FolderStore(tmp_path)
    write_json(store, CATALOG_PATH, {})
    with pytest.raises(CatalogError, match=f"{CATALOG_PATH}: "):
        camera_for_video(store, VIDEO)
