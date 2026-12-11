"""The studio server in foot mode, on the gappy clip (no real footage)."""

import pytest
from fastapi.testclient import TestClient

from dinkdata.contracts.feet import FOOT_LABELS
from dinkdata.studio import feet
from dinkdata.studio.server import create_app
from tests.fixtures.folder_store import FolderStore
from tests.fixtures.make_gappy_clip import KEPT, camera_t, read_number
from tests.studio.test_server_events import GOLD, VIDEO_ID, frames_table, picture

FEET = f"feet/{VIDEO_ID}/marti"
GOLD_SERVES = (0.2, 0.8)
"""The serves in test_server_events' rally gold."""


@pytest.fixture
def times() -> list[float]:
    return [camera_t(n) for n in KEPT]


@pytest.fixture
def frames(tmp_path, times):
    from dinkdata.contracts.frames import FRAMES

    path = tmp_path / "videos" / f"{VIDEO_ID}.frames.parquet"
    path.parent.mkdir(parents=True)
    FRAMES.write(frames_table(times), path)
    return path


@pytest.fixture
def labels(tmp_path):
    from tests.studio.test_server_events import gold_labels

    folder = tmp_path / "labels" / GOLD
    folder.mkdir(parents=True)
    (folder / "v1.json").write_text(gold_labels())
    return tmp_path / "labels"


@pytest.fixture
def r2(tmp_path):
    return FolderStore(tmp_path / "r2")


def app(gappy_clip, frames, labels, r2, **options):
    return create_app(
        gappy_clip, VIDEO_ID, "marti", labels, mode="feet", frames=frames, store=r2, **options
    )


@pytest.fixture
def client(gappy_clip, frames, labels, r2):
    return TestClient(app(gappy_clip, frames, labels, r2, split="test"))


def four_feet(frame: int) -> dict:
    return {
        "frame": frame,
        "feet": [
            {"status": "visible", "x": 10.5, "y": 30.0},
            {"status": "visible", "x": 40.0, "y": 31.5},
            {"status": "hidden"},
            {"status": "out_of_frame"},
        ],
    }


def test_the_session_lists_one_frame_per_gold_serve(client, times):
    session = client.get("/api/session").json()
    expected = [feet.nearest_frame(times, max(0.0, t - feet.LEAD_S)) for t in GOLD_SERVES]
    assert [f["frame"] for f in session["frames"]] == sorted(set(expected))
    assert all(f["feet"] == [] and f["planned"] for f in session["frames"])
    assert session["split"] == "test"
    assert session["version"] == 0
    assert session["frame_url"] == f"/api/frame/{VIDEO_ID}"
    assert session["frame_count"] == len(KEPT)
    assert (session["width"], session["height"]) == (64, 48)


def test_a_planned_frame_comes_back_exactly(client):
    frame = client.get("/api/session").json()["frames"][-1]["frame"]
    assert read_number(picture(client.get(f"/api/frame/{VIDEO_ID}/{frame}"))) == KEPT[frame]


def test_a_save_writes_a_valid_version_with_frame_timestamps_and_uploads_it(client, labels, r2):
    session = client.get("/api/session").json()
    frame = session["frames"][-1]["frame"]
    response = client.post("/api/save", json={"frames": [four_feet(frame)]})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["version"] == 1
    assert body["uploaded"] is True
    assert body["finished"] == 1
    path = labels / FEET / "v1.parquet"
    table = FOOT_LABELS.read(path)
    assert table.column("frame").to_pylist() == [frame] * 4
    assert table.column("t").to_pylist() == pytest.approx([camera_t(KEPT[frame])] * 4)
    assert set(table.column("split").to_pylist()) == {"test"}
    assert f"labels/{FEET}/v1.parquet" in r2.puts


def test_the_next_session_starts_from_the_latest_version(client):
    frame = client.get("/api/session").json()["frames"][0]["frame"]
    client.post("/api/save", json={"frames": [four_feet(frame)]})
    two = four_feet(frame)
    two["feet"] = two["feet"][:2]
    assert client.post("/api/save", json={"frames": [two]}).json()["version"] == 2
    session = client.get("/api/session").json()
    assert session["version"] == 2
    assert len(session["frames"][0]["feet"]) == 2


def test_saving_nothing_is_refused(client, labels):
    response = client.post("/api/save", json={"frames": [{"frame": 1, "feet": []}]})
    assert response.status_code == 422
    assert not (labels / FEET).exists()


def test_a_frame_outside_the_video_is_refused(client):
    response = client.post("/api/save", json={"frames": [four_feet(len(KEPT))]})
    assert response.status_code == 422
    assert "outside" in response.json()["errors"][0]


def test_foot_mode_needs_the_split(gappy_clip, frames, labels, r2):
    with pytest.raises(ValueError, match="split"):
        app(gappy_clip, frames, labels, r2)


def test_foot_mode_needs_rally_gold(gappy_clip, frames, tmp_path, r2):
    with pytest.raises(ValueError, match="rally gold"):
        app(gappy_clip, frames, tmp_path / "empty", r2, split="test")


def test_foot_mode_can_use_someone_elses_rally_gold(gappy_clip, frames, labels, r2):
    folder = labels / f"gold-rallies/{VIDEO_ID}/robby"
    folder.mkdir(parents=True)
    (labels / GOLD / "v1.json").rename(folder / "v1.json")
    client = TestClient(app(gappy_clip, frames, labels, r2, split="test", rallies_from="robby"))
    assert client.get("/api/session").json()["rallies_from"] == "robby"


def test_an_invalid_saved_file_is_refused_with_its_errors(client, labels):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tests.contracts.examples import example

    rows = example("foot_labels")
    rows[-1]["split"] = "dev"
    folder = labels / FEET
    folder.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=FOOT_LABELS.schema), folder / "v1.parquet")
    response = client.get("/api/session")
    assert response.status_code == 422
    assert "the same on every row" in response.json()["detail"]


def test_the_session_says_whether_rally_gold_came_fresh_from_r2(client):
    assert client.get("/api/session").json()["rally_gold_refreshed"] is True
