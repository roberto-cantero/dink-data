"""The studio server in named foot mode, on the gappy clip (no real footage)."""

import pytest
from fastapi.testclient import TestClient

from dinkdata.contracts.named_feet import NAMED_FOOT_LABELS
from dinkdata.studio import named_feet
from dinkdata.studio.server import create_app
from tests.fixtures.folder_store import FolderStore
from tests.fixtures.make_gappy_clip import KEPT, camera_t
from tests.studio.test_server_events import GOLD, VIDEO_ID, frames_table

NAMED = f"named_feet/{VIDEO_ID}/marti"
FEET = f"feet/{VIDEO_ID}/marti"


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
        gappy_clip, VIDEO_ID, "marti", labels, mode="named_feet", frames=frames, store=r2, **options
    )


@pytest.fixture
def client(gappy_clip, frames, labels, r2):
    return TestClient(app(gappy_clip, frames, labels, r2, split="test", count=4))


def four_named(frame: int) -> dict:
    return {
        "frame": frame,
        "feet": [
            {"player_id": "p2", "status": "visible", "x": 40.0, "y": 31.5},
            {"player_id": "p1", "status": "visible", "x": 10.5, "y": 30.0},
            {"player_id": "p3", "status": "hidden"},
            {"player_id": "p4", "status": "out_of_frame"},
        ],
    }


def test_the_session_lists_frames_spread_through_rally_time(client, labels, times):
    from dinkdata.contracts.common import load
    from dinkdata.contracts.rallies import RallyLabels

    session = client.get("/api/session").json()
    assert session["mode"] == "named_feet"
    assert session["split"] == "test"
    assert session["version"] == 0
    assert session["video_url"] == "/video"
    gold = load(RallyLabels, labels / GOLD / "v1.json")
    assert [f["frame"] for f in session["frames"]] == named_feet.plan(gold, times, 4)
    assert all(f["feet"] == [] and f["planned"] for f in session["frames"])


def test_each_frame_carries_its_game_and_its_rallys_gold_server(client):
    frames = client.get("/api/session").json()["frames"]
    assert {f["game"] for f in frames} == {0}
    assert {f["server"] for f in frames} == {"p1"}


def test_the_page_is_the_named_foot_page(client):
    page = client.get("/").text
    assert "named_feet.js" in page
    assert client.get("/static/named_feet.js").status_code == 200


def test_the_hidden_clip_never_covers_the_frame(client):
    # rally.css gives every video display: block, which beats the hidden attribute.
    assert "#clip[hidden] { display: none; }" in client.get("/static/named_feet.css").text


def test_the_video_is_served_for_the_play_around_button(client):
    response = client.get("/video")
    assert response.status_code == 200
    assert response.headers["content-type"] == "video/mp4"


def test_a_save_writes_a_valid_version_with_frame_timestamps_and_uploads_it(client, labels, r2):
    frame = client.get("/api/session").json()["frames"][-1]["frame"]
    response = client.post("/api/save", json={"frames": [four_named(frame)]})
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["version"], body["uploaded"], body["finished"]) == (1, True, 1)
    table = NAMED_FOOT_LABELS.read(labels / NAMED / "v1.parquet")
    assert table.column("player_id").to_pylist() == ["p1", "p2", "p3", "p4"]
    assert table.column("t").to_pylist() == pytest.approx([camera_t(KEPT[frame])] * 4)
    assert f"labels/{NAMED}/v1.parquet" in r2.puts
    assert not (labels / FEET).exists()


def test_the_next_session_starts_from_the_latest_version(client):
    frame = client.get("/api/session").json()["frames"][0]["frame"]
    client.post("/api/save", json={"frames": [four_named(frame)]})
    two = four_named(frame)
    two["feet"] = two["feet"][:2]
    assert client.post("/api/save", json={"frames": [two]}).json()["version"] == 2
    session = client.get("/api/session").json()
    assert session["version"] == 2
    assert {f["player_id"] for f in session["frames"][0]["feet"]} == {"p1", "p2"}


def test_a_player_named_twice_is_refused(client, labels):
    twice = four_named(1)
    twice["feet"][1]["player_id"] = "p2"
    assert client.post("/api/save", json={"frames": [twice]}).status_code == 422
    assert not (labels / NAMED).exists()


def test_saving_nothing_is_refused(client, labels):
    response = client.post("/api/save", json={"frames": [{"frame": 1, "feet": []}]})
    assert response.status_code == 422
    assert not (labels / NAMED).exists()


def test_named_foot_mode_needs_the_split(gappy_clip, frames, labels, r2):
    with pytest.raises(ValueError, match="split"):
        app(gappy_clip, frames, labels, r2)


def test_named_foot_mode_needs_rally_gold(gappy_clip, frames, tmp_path, r2):
    with pytest.raises(ValueError, match="rally gold"):
        app(gappy_clip, frames, tmp_path / "empty", r2, split="test")


def test_an_invalid_saved_file_is_refused_with_its_errors(client, labels):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tests.contracts.examples import example

    rows = example("named_foot_labels")
    rows[-1]["split"] = "dev"
    folder = labels / NAMED
    folder.mkdir(parents=True)
    schema = NAMED_FOOT_LABELS.schema
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), folder / "v1.parquet")
    response = client.get("/api/session")
    assert response.status_code == 422
    assert "the same on every row" in response.json()["detail"]
