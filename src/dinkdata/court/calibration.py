"""Find a video's calibration in the bucket, through the same store as `dink eval`.

The store is `data/r2/` by default or R2 itself. A video's camera comes from the catalog, and
its calibration is the highest version under `cameras/{camera_id}/`. That version can be newer
than the video, so it is wrong if the camera moved in between.
"""

import re
import tempfile
from pathlib import Path

from pydantic import ValidationError

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.catalog import CATALOG
from dinkdata.contracts.common import load
from dinkdata.data import r2
from dinkdata.data.ingest import CATALOG_PATH


class CatalogError(LookupError):
    """The bucket's catalog is missing or invalid, or has no row for the video."""


class CalibrationFileError(ValueError):
    """A calibration file is invalid. The message starts with its bucket path."""

    def __init__(self, path: str, problem: str) -> None:
        super().__init__(f"{path}: {problem}")
        self.path = path
        self.problem = problem


def camera_for_video(store: r2.ListingStore, video_id: str) -> CameraCalibration | None:
    """The latest calibration of the video's catalog camera, or None when it has none.

    Raises `CatalogError` when the catalog is missing, invalid or doesn't list the video, and
    `CalibrationFileError` when the latest calibration is invalid.
    """
    if not store.exists(CATALOG_PATH):
        raise CatalogError(f"{CATALOG_PATH}: the bucket has no catalog")
    with tempfile.TemporaryDirectory() as work:
        local = Path(work) / "catalog.parquet"
        store.get(CATALOG_PATH, local)
        try:
            rows = CATALOG.rows(CATALOG.read(local))
        except (ValidationError, ValueError, OSError) as error:
            raise CatalogError(f"{CATALOG_PATH}: {error}") from None
    camera_ids = [row.camera_id for row in rows if row.video_id == video_id]
    if not camera_ids:
        raise CatalogError(f"{CATALOG_PATH} has no {video_id}")
    return latest_calibration(store, camera_ids[0])


def latest_calibration(store: r2.ListingStore, camera_id: str) -> CameraCalibration | None:
    """The highest version of `cameras/{camera_id}/v{n}/camera.json`, or None when there is none.

    Raises `CalibrationFileError` when that file breaks the contract or names another camera
    or version than its folder.
    """
    names = store.files(f"cameras/{camera_id}")
    matches = (re.fullmatch(r"v([1-9][0-9]*)/camera\.json", name) for name in names)
    versions = [int(m.group(1)) for m in matches if m]
    if not versions:
        return None
    version = max(versions)
    path = f"cameras/{camera_id}/v{version}/camera.json"
    with tempfile.TemporaryDirectory() as work:
        local = Path(work) / "camera.json"
        store.get(path, local)
        try:
            camera = load(CameraCalibration, local)
        except (ValidationError, ValueError, OSError) as error:
            raise CalibrationFileError(path, str(error)) from None
    if (camera.camera_id, camera.version) != (camera_id, version):
        raise CalibrationFileError(path, f"is {camera.camera_id} v{camera.version}")
    return camera
