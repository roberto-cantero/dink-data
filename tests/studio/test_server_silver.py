"""The studio server in events mode with silver labels, on the gappy clip (no real footage).

Silver starts from Claude's draft game log instead of rally gold, saves to its own folder and
never asks for a winner (ADR 0022).
"""

import json
from collections.abc import Sequence
from typing import Any

import pytest
from fastapi.testclient import TestClient

from dinkdata.contracts.common import load
from dinkdata.contracts.frames import FRAMES, check_log_frames
from dinkdata.contracts.game_log import EventLog
from dinkdata.studio.server import create_app
from tests.fixtures.folder_store import FolderStore
from tests.fixtures.make_gappy_clip import KEPT, camera_t
from tests.studio.test_server_events import VIDEO_ID, frames_table

DRAFTS = f"silver-drafts/{VIDEO_ID}/claude"
SILVER = f"silver-events/{VIDEO_ID}/robby"
TIMES = [camera_t(n) for n in KEPT]
CROP = f"labels/{DRAFTS}/crops/p1/v1.png"


def timed(marks: Any, times: Sequence[float]) -> Any:
    """The marks with every `t` filled in from its frame."""
    if isinstance(marks, list):
        return [timed(m, times) for m in marks]
    if not isinstance(marks, dict):
        return marks
    filled = {key: timed(value, times) for key, value in marks.items()}
    for frame, t in (("frame", "t"), ("start_frame", "start_t"), ("end_frame", "end_t")):
        if frame in filled:
            filled[t] = times[filled[frame]]
    return filled


def span(start: int, end: int) -> dict:
    return {"start_frame": start, "end_frame": end}


def hit(name: str, frame: int, player: str | None, shot: int) -> dict:
    mark = {"id": name, "type": "hit", "frame": frame, "player": player}
    return mark | {"shot_index": shot, "volley": False, "conf": 1.0}


def bounce(name: str, frame: int, xy: tuple[float, float] | None) -> dict:
    mark = {"id": name, "type": "bounce", "frame": frame, "image_xy": xy}
    return mark | {"court_xy": None, "in": None, "close_call": False, "conf": 1.0}


def net(name: str, frame: int) -> dict:
    return {"id": name, "type": "net", "frame": frame, "conf": 1.0}


def draft_rally(name: str, start: int, end: int, server: str, reason: str, events: list) -> dict:
    return {
        "id": name,
        **span(start, end),
        "serve": {"server": server, "side": "left", "receiver": None, "conf": 1.0},
        "winner_team": None,
        "winner_source": None,
        "replay": False,
        "end_reason": reason,
        "reviewed": False,
        "conf": 1.0,
        "events": events,
    }


def draft(times: Sequence[float] = TIMES, dropped: int = 4) -> dict:
    """Two rallies as Claude drafts them. The second one's server is wrong: p3 hits first."""
    first = [hit("e1", 5, "p1", 1), bounce("e2", 8, (20.0, 30.0)), net("e3", 12)]
    second = [
        hit("e4", 22, "p3", 1),
        bounce("e5", 25, (40.0, 12.5)),
        hit("e6", 28, "p2", 2),
        bounce("e7", 33, None),
    ]
    log = {
        "schema": "dinkdata.events/v3",
        "video": {
            "id": VIDEO_ID,
            "fps_nominal": 30.0,
            "frames": f"videos/{VIDEO_ID}.frames.parquet",
            "dropped_frames": dropped,
        },
        "camera": None,
        "players": [
            {
                "id": p,
                "team": "A" if p in ("p1", "p2") else "B",
                "label": f"Player {p[1]}",
                "crop": CROP if p == "p1" else None,
            }
            for p in ("p1", "p2", "p3", "p4")
        ],
        "segments": [{"type": "game", **span(4, 36), "conf": 1.0}],
        "games": [
            {
                "id": "g1",
                **span(4, 36),
                "rallies": [
                    draft_rally("g1_r1", 5, 13, "p1", "net", first),
                    draft_rally("g1_r2", 22, 34, "p1", "out", second),
                ],
            }
        ],
    }
    return timed(log, times)


def write_draft(labels, data: dict, version: int = 1) -> None:
    folder = labels / DRAFTS
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"v{version}.json").write_text(json.dumps(data))


@pytest.fixture
def frames(tmp_path):
    path = tmp_path / f"{VIDEO_ID}.frames.parquet"
    FRAMES.write(frames_table(TIMES, dropped=4), path)
    return path


@pytest.fixture
def labels(tmp_path):
    write_draft(tmp_path / "labels", draft())
    return tmp_path / "labels"


@pytest.fixture
def r2(tmp_path):
    return FolderStore(tmp_path / "r2")


@pytest.fixture
def silver(gappy_clip, frames, labels):
    """Opens the studio on the draft, as `dink studio --label <video_id> --silver` does."""

    def open_(**options) -> TestClient:
        given = {"mode": "events", "frames": frames, "silver": True, "split": "train"} | options
        return TestClient(create_app(gappy_clip, VIDEO_ID, "robby", labels, **given))

    return open_


def accepted(session: dict) -> dict:
    """The session's marks with every start, end and proposed end reason accepted."""
    marks = session["marks"]
    for r, view in zip(marks["rallies"], session["review"]["rallies"], strict=True):
        r["confirmed"] = ["start", "end"]
        r["end_reason"] = view["proposed_end_reason"]
    return marks


def test_a_draft_opens_and_saves_as_silver_with_no_winner(silver, labels, frames, r2):
    client = silver(store=r2)
    session = client.get("/api/session").json()
    first, second = session["marks"]["rallies"]
    assert (first["start_frame"], first["end_frame"]) == (5, 13)
    assert [(e["type"], e["frame"]) for e in second["events"]] == [
        ("hit", 22),
        ("bounce", 25),
        ("hit", 28),
        ("bounce", 33),
    ]

    saved = client.post("/api/save", json=accepted(session)).json()
    assert (saved["path"], saved["reviewed"], saved["rallies"]) == (f"{SILVER}/v1.json", 2, 2)
    assert r2.puts == [f"labels/{SILVER}/v1.json"]

    log = load(EventLog, labels / SILVER / "v1.json")
    assert log.schema_ == "dinkdata.events/v3"
    assert check_log_frames(log, FRAMES.read(frames)) == []
    rallies = log.games[0].rallies
    assert [r.reviewed for r in rallies] == [True, True]
    assert [(r.winner_team, r.winner_source) for r in rallies] == [(None, None)] * 2
    assert [r.end_reason for r in rallies] == ["net", "out"]
    assert [r.serve.side for r in rallies] == ["left", "left"]
    assert [p.crop for p in log.players] == [CROP, None, None, None]


# ---- what settles a rally ----


def test_the_draft_waits_for_its_start_end_and_end_reason_and_never_for_a_winner(silver):
    review = silver().get("/api/session").json()["review"]
    for view in review["rallies"]:
        assert sorted(i["what"] for i in view["uncertain"]) == ["end", "end_reason", "start"]
        assert not view["reviewed"]
    assert [v["proposed_end_reason"] for v in review["rallies"]] == ["net", "out"]


@pytest.mark.parametrize("missing", ["start", "end", "end_reason"])
def test_a_silver_rally_with_one_thing_unsettled_isnt_reviewed(silver, missing):
    client = silver()
    marks = accepted(client.get("/api/session").json())
    if missing == "end_reason":
        marks["rallies"][0]["end_reason"] = None
    else:
        marks["rallies"][0]["confirmed"].remove(missing)
    views = client.post("/api/check", json=marks).json()["rallies"]
    assert [v["reviewed"] for v in views] == [False, True]
    assert [i["what"] for i in views[0]["uncertain"]] == [missing]


def test_a_draft_with_winners_still_saves_none(silver, labels):
    data = draft()
    data["games"][0]["rallies"][0] |= {"winner_team": "B", "winner_source": "label"}
    write_draft(labels, data)
    client = silver()
    client.post("/api/save", json=accepted(client.get("/api/session").json()))
    saved = load(EventLog, labels / SILVER / "v1.json").games[0].rallies[0]
    assert saved.winner_team is None and saved.winner_source is None


def test_silver_marks_with_a_winner_are_refused(silver, labels):
    client = silver()
    marks = accepted(client.get("/api/session").json())
    marks["rallies"][0]["winner"] = "A"
    response = client.post("/api/save", json=marks)
    assert response.status_code == 422
    assert "winner" in response.json()["errors"][0]
    assert not (labels / SILVER).exists()


# ---- the server is the first hit's hitter ----


def saved_serves(client: TestClient, labels, marks: dict) -> list[tuple]:
    path = client.post("/api/save", json=marks).json()["path"]
    rallies = load(EventLog, labels / path).games[0].rallies
    return [(r.serve.server, r.serve.receiver) for r in rallies]


def test_the_first_hits_hitter_is_the_server_whatever_the_draft_says(silver, labels):
    """The draft says p1 serves the second rally, but p3 hits first."""
    client = silver()
    session = client.get("/api/session").json()
    assert session["review"]["rallies"][1]["server"] == "p3"
    assert not session["review"]["rallies"][1]["warnings"]
    marks = accepted(session)
    assert saved_serves(client, labels, marks) == [("p1", None), ("p3", "p2")]
    marks["rallies"][0]["events"][0]["player"] = "p2"
    assert saved_serves(client, labels, marks) == [("p2", None), ("p3", "p2")]


def test_a_rally_that_doesnt_start_with_a_hit_keeps_the_drafts_server_and_is_flagged(
    silver, labels
):
    """Without the serve, the first hit marked is the return, so its hitter isn't the server."""
    client = silver()
    marks = accepted(client.get("/api/session").json())
    second = marks["rallies"][1]
    second["events"] = second["events"][1:]  # the bounce of the serve now comes first
    second["events"].append({"id": "late", "type": "hit", "frame": 34, "player": "p3"})
    view = client.post("/api/check", json=marks).json()["rallies"][1]
    assert view["server"] == "p1"
    assert len(view["warnings"]) == 1 and "doesn't start with a hit" in view["warnings"][0]
    assert view["reviewed"]
    assert saved_serves(client, labels, marks)[1] == ("p1", None)


def test_a_first_hit_with_no_hitter_keeps_the_drafts_server(silver, labels):
    client = silver()
    marks = accepted(client.get("/api/session").json())
    marks["rallies"][1]["events"][0]["player"] = None
    view = client.post("/api/check", json=marks).json()["rallies"][1]
    assert view["server"] == "p1"
    assert [i["what"] for i in view["uncertain"]] == ["hitter"]


# ---- saved files, newer drafts and refusals ----


def test_a_saved_silver_file_reopens_with_robbys_edits_on_top_of_the_draft(silver, labels):
    client = silver()
    marks = accepted(client.get("/api/session").json())
    marks["rallies"][0]["events"] = marks["rallies"][0]["events"][:1]
    marks["rallies"][0]["end_frame"] = 14
    client.post("/api/save", json=marks)

    again = silver().get("/api/session").json()
    assert again["version"] == 1
    first = again["marks"]["rallies"][0]
    assert [(e["type"], e["frame"]) for e in first["events"]] == [("hit", 5)]
    assert first["end_frame"] == 14
    assert all(v["reviewed"] for v in again["review"]["rallies"])


def test_a_newer_draft_replaces_the_rallies_nobody_touched_and_no_others(silver, labels):
    """A save holds every rally, so the ones still as Claude drafted them must not hide a newer
    draft. Edited and reviewed rallies stay as saved."""
    client = silver()
    session = client.get("/api/session").json()
    marks = session["marks"]
    marks["rallies"][0]["events"] = marks["rallies"][0]["events"][:2]  # edited, not reviewed
    client.post("/api/save", json=marks)

    newer = draft()
    first, second = newer["games"][0]["rallies"]
    first["events"][0]["player"] = "p2"
    second["start_frame"] = 21
    second["events"][2]["player"] = "p1"
    write_draft(labels, timed(newer, TIMES), version=2)

    again = silver().get("/api/session").json()
    kept, replaced = again["marks"]["rallies"]
    assert [(e["type"], e["player"]) for e in kept["events"]] == [("hit", "p1"), ("bounce", None)]
    assert replaced["start_frame"] == 21
    assert [e["player"] for e in replaced["events"]] == ["p3", None, "p1", None]
    assert replaced["confirmed"] == []
    assert again["review"]["orphans"] == []


def write_draft_that_moves_the_first_rally(labels) -> None:
    newer = draft()
    newer["games"][0]["rallies"][0] |= {"start_frame": 4, "end_frame": 14}
    write_draft(labels, timed(newer, TIMES), version=2)


def test_a_start_and_end_moved_by_a_newer_draft_arent_accepted(silver, labels):
    """The labeller set only the end reason, so the rally isn't reviewed (K19)."""
    client = silver()
    marks = client.get("/api/session").json()["marks"]
    marks["rallies"][0]["end_reason"] = "net"
    client.post("/api/save", json=marks)
    write_draft_that_moves_the_first_rally(labels)

    client = silver()
    session = client.get("/api/session").json()
    first = session["marks"]["rallies"][0]
    assert (first["start_frame"], first["end_frame"], first["confirmed"]) == (5, 13, [])
    view = session["review"]["rallies"][0]
    assert not view["reviewed"]
    assert [i["what"] for i in view["uncertain"]] == ["start", "end"]
    path = client.post("/api/save", json=session["marks"]).json()["path"]
    assert not load(EventLog, labels / path).games[0].rallies[0].reviewed


def test_a_start_the_labeller_moved_stays_accepted_after_a_newer_draft(silver, labels):
    client = silver()
    marks = client.get("/api/session").json()["marks"]
    marks["rallies"][0] |= {"start_frame": 3, "confirmed": ["start"], "end_reason": "net"}
    client.post("/api/save", json=marks)
    write_draft_that_moves_the_first_rally(labels)

    session = silver().get("/api/session").json()
    first = session["marks"]["rallies"][0]
    assert (first["start_frame"], first["confirmed"]) == (3, ["start"])
    assert not session["review"]["rallies"][0]["reviewed"]


def test_a_reviewed_silver_rally_stays_reviewed_after_a_newer_draft(silver, labels):
    client = silver()
    client.post("/api/save", json=accepted(client.get("/api/session").json()))
    write_draft_that_moves_the_first_rally(labels)
    views = silver().get("/api/session").json()["review"]["rallies"]
    assert [v["reviewed"] for v in views] == [True, True]


def test_a_rally_gone_from_a_newer_draft_waits_for_the_labeller(silver, labels):
    client = silver()
    client.post("/api/save", json=accepted(client.get("/api/session").json()))
    newer = draft()
    del newer["games"][0]["rallies"][1]
    write_draft(labels, newer, version=2)
    session = silver().get("/api/session").json()
    assert session["draft"]["version"] == 2
    (orphan,) = session["review"]["orphans"]
    assert "draft" in orphan and "rally gold" not in orphan


def test_the_draft_comes_from_r2_when_its_missing_here(gappy_clip, frames, tmp_path, r2):
    write_draft(r2.root / "labels", draft())
    app = create_app(
        gappy_clip,
        VIDEO_ID,
        "robby",
        tmp_path / "fresh",
        mode="events",
        frames=frames,
        store=r2,
        silver=True,
        split="train",
    )
    session = TestClient(app).get("/api/session").json()
    assert session["draft"] == {"version": 1, "refreshed": True, "error": None}
    assert session["rally_gold"] is None


@pytest.mark.parametrize("split", ["dev", "test", None])
def test_silver_is_refused_unless_the_game_is_in_train(silver, labels, split):
    with pytest.raises(ValueError, match="train"):
        silver(split=split)
    assert not (labels / "silver-events").exists()


@pytest.mark.parametrize("mode", ["rally", "feet", "named_feet"])
def test_silver_is_only_for_events_mode(silver, mode):
    with pytest.raises(ValueError, match="events mode"):
        silver(mode=mode)


def test_silver_doesnt_take_another_labellers_rally_gold(silver):
    with pytest.raises(ValueError, match="rally gold"):
        silver(rallies_from="marti")


def test_a_missing_draft_says_where_it_goes(silver, labels):
    (labels / DRAFTS / "v1.json").unlink()
    with pytest.raises(ValueError, match=f"labels/{DRAFTS}"):
        silver()


def test_a_draft_that_isnt_a_game_log_stops_the_app(silver, labels):
    write_draft(labels, {"schema": "dinkdata.rallies/v2"})
    with pytest.raises(ValueError, match=f"{DRAFTS}/v1.json isn't a valid game log"):
        silver()


def test_a_draft_of_another_video_stops_the_app(silver, labels):
    data = draft()
    data["video"]["id"] = "v_5eed00000000ffff"
    write_draft(labels, data)
    with pytest.raises(ValueError, match="another video"):
        silver()


def test_a_draft_whose_times_arent_the_videos_stops_the_app(silver, labels):
    """A draft with times from frame / 30 would drift after the first dropped frame."""
    data = draft()
    event = data["games"][0]["rallies"][1]["events"][0]
    event["t"] = event["frame"] / 30 + 0.05
    data["games"][0]["rallies"][1]["start_t"] = event["t"]
    write_draft(labels, data)
    with pytest.raises(ValueError, match="doesn't match frame 22"):
        silver()
