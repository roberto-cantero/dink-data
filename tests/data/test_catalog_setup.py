"""Setting a camera's setup on its catalog rows, with the folder store. Synthetic ids only."""

import pytest

from dinkdata.contracts.catalog import CATALOG, CatalogRow
from dinkdata.data import ingest
from tests.fixtures.folder_store import FolderStore

CAMERA = "c_5eed00000000cb01"
OTHER = "c_5eed00000000cb02"


@pytest.fixture
def store(tmp_path):
    return FolderStore(tmp_path / "r2")


def row(video: int, camera: str, setup: str | None = None) -> CatalogRow:
    return CatalogRow(
        video_id=f"v_5eed00000000cb{video:02d}",
        facility_id="f_5eed00000000cb21",
        camera_id=camera,
        uploaded_at=None,
        duration_s=60.0,
        fps_nominal=30.0,
        size_bytes=1000,
        setup=setup,  # type: ignore[arg-type]
        split="train",
        fetched=True,
        notes=None,
    )


def save_catalog(store: FolderStore, tmp_path, rows: list[CatalogRow]) -> None:
    path = tmp_path / "catalog.parquet"
    CATALOG.write(CATALOG.table(rows), path)
    store.put(path, ingest.CATALOG_PATH, overwrite=True)
    store.puts.clear()


def another_write(store: FolderStore, rows: list[CatalogRow]) -> None:
    """Another person's write, straight to the bucket, as R2 would see it."""
    CATALOG.write(CATALOG.table(rows), store.root / ingest.CATALOG_PATH)


def setups(store: FolderStore) -> dict[str, str | None]:
    rows = CATALOG.rows(CATALOG.read(store.root / ingest.CATALOG_PATH))
    return {r.video_id[-2:]: r.setup for r in rows}


def test_every_row_of_the_camera_gets_the_setup_and_others_stay(store, tmp_path):
    save_catalog(store, tmp_path, [row(1, CAMERA), row(2, OTHER, "dtl_low"), row(3, CAMERA)])

    changed = ingest.set_setup(store, CAMERA, "diagonal")

    assert changed == 2
    assert setups(store) == {"01": "diagonal", "02": "dtl_low", "03": "diagonal"}
    assert store.puts == [ingest.CATALOG_PATH]


def test_a_new_calibration_replaces_an_older_setup(store, tmp_path):
    save_catalog(store, tmp_path, [row(1, CAMERA, "dtl_low")])
    assert ingest.set_setup(store, CAMERA, "dtl_high") == 1
    assert setups(store) == {"01": "dtl_high"}


def test_nothing_is_written_when_the_rows_already_have_the_setup(store, tmp_path):
    save_catalog(store, tmp_path, [row(1, CAMERA, "dtl_high"), row(2, OTHER)])
    assert ingest.set_setup(store, CAMERA, "dtl_high") == 0
    assert store.puts == []


def test_a_camera_with_no_rows_changes_nothing(store, tmp_path):
    save_catalog(store, tmp_path, [row(2, OTHER)])
    assert ingest.set_setup(store, CAMERA, "dtl_low") == 0
    assert store.puts == []


def test_no_catalog_changes_nothing(store):
    assert ingest.set_setup(store, CAMERA, "dtl_low") == 0
    assert store.puts == []


def test_a_concurrent_catalog_write_is_retried_and_kept(store, tmp_path):
    """Another ingest adds a row between this read and this write. Both changes survive."""
    save_catalog(store, tmp_path, [row(1, CAMERA)])
    fired: list[str] = []

    def other_ingest(path: str) -> None:
        if not fired:
            fired.append(path)
            another_write(store, [row(1, CAMERA), row(4, CAMERA), row(5, OTHER)])

    store.before_write = other_ingest

    assert ingest.set_setup(store, CAMERA, "dtl_low") == 2

    assert fired == [ingest.CATALOG_PATH]
    assert setups(store) == {"01": "dtl_low", "04": "dtl_low", "05": None}


def test_a_catalog_that_keeps_changing_gives_up_with_an_error(store, tmp_path):
    save_catalog(store, tmp_path, [row(1, CAMERA)])
    count = iter(range(10, 99))

    def keep_changing(_path: str) -> None:
        another_write(store, [row(1, CAMERA), row(next(count), OTHER)])

    store.before_write = keep_changing
    with pytest.raises(ValueError, match="kept changing"):
        ingest.set_setup(store, CAMERA, "dtl_low")
