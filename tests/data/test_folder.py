"""The folder store: a local folder laid out like the R2 bucket."""

import pytest

from dinkdata.data import r2
from dinkdata.data.folder import FolderStore


@pytest.fixture
def store(tmp_path):
    return FolderStore(tmp_path / "bucket")


def write(store: FolderStore, path: str, text: str) -> None:
    target = store.root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)


def test_it_is_a_listing_store(store):
    listing: r2.ListingStore = store
    assert listing.files("labels") == []


def test_files_lists_every_file_under_a_folder(store):
    write(store, "labels/gold-events/v_1/marti/v1.json", "{}")
    write(store, "labels/gold-events/v_1/robby/v2.json", "{}")
    write(store, "labels/gold-rallies/v_1/marti/v1.json", "{}")
    assert store.files("labels/gold-events") == ["v_1/marti/v1.json", "v_1/robby/v2.json"]


def test_versions_lists_label_versions_under_a_prefix(store):
    for name in ("v1.json", "v3.json", "v10.json", "notes.txt", "crops/p1/v4.png"):
        write(store, f"labels/gold-rallies/v_1/marti/{name}", "{}")
    assert r2.versions(store, "labels/gold-rallies/v_1/marti") == [1, 3, 10]


def test_put_refuses_to_replace_unless_asked(store, tmp_path):
    local = tmp_path / "local.txt"
    local.write_text("first")
    store.put(local, "eval/a.csv")
    with pytest.raises(FileExistsError):
        store.put(local, "eval/a.csv")
    local.write_text("second")
    store.put(local, "eval/a.csv", overwrite=True)
    assert (store.root / "eval/a.csv").read_text() == "second"


def test_put_if_checks_the_etag(store, tmp_path):
    local, copy = tmp_path / "local.txt", tmp_path / "copy.txt"
    local.write_text("first")
    assert store.get_versioned("eval/a.csv", copy) is None
    assert store.put_if(local, "eval/a.csv", None)
    assert not store.put_if(local, "eval/a.csv", None)
    etag = store.get_versioned("eval/a.csv", copy)
    assert copy.read_text() == "first"
    local.write_text("second")
    assert store.put_if(local, "eval/a.csv", etag)
    assert not store.put_if(local, "eval/a.csv", etag)


@pytest.mark.parametrize("path", ["../outside.txt", "/etc/hosts", "a/../../b"])
def test_paths_stay_inside_the_folder(store, path):
    with pytest.raises(ValueError, match="inside"):
        store.exists(path)
