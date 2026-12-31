"""Every studio page in a real browser: mark, click Save, then read the saved file. The reel's web
page is here too, because it plays a recording the same way.

The other studio tests call the server, so they never run the pages' JavaScript. These drive the
installed Google Chrome against the real app on a free port, with a synthetic clip, a temporary
labels folder and a folder in place of R2.

Without Chrome they skip, as on a GPU pod. In CI a missing Chrome fails them, so they can't stop
running without anyone noticing.
"""

import math
import os
import re
import socket
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from playwright.sync_api import Browser, ConsoleMessage, Locator, Page, expect, sync_playwright
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeout

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.camera_clicks import COURT_LINES, FLOOR_KEYPOINTS, NET_TOPS, CameraClicks
from dinkdata.contracts.common import load
from dinkdata.contracts.events import Bounce, Hit
from dinkdata.contracts.feet import FOOT_LABELS
from dinkdata.contracts.frames import FRAMES
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.highlights import Clip, Reel
from dinkdata.contracts.named_feet import NAMED_FOOT_LABELS
from dinkdata.contracts.rallies import RallyLabels
from dinkdata.highlights.player import write_player_page
from dinkdata.studio.server import STATIC, create_app, create_calibrate_app
from dinkdata.video.reader import first_timestamp
from tests.fixtures.folder_store import FolderStore
from tests.fixtures.make_browser_clip import (
    BALL_COLOUR,
    BALL_START,
    BALL_STEP,
    DURATION,
    FLOOR_POINTS,
    KEPT,
    MARKERS,
    PLAYER_COLOURS,
    make_browser_clip,
)
from tests.fixtures.make_gappy_clip import camera_t
from tests.studio.test_calibrate import CAMERA, clicks_body
from tests.studio.test_server_events import GOLD, VIDEO_ID, frames_table, gold_labels
from tests.studio.test_server_silver import SILVER, draft, write_draft

TIMES = [camera_t(n) for n in KEPT]
WITHIN_A_PIXEL = 1.0
WAIT_MS = 10_000
"""How long a page may take to reach a state before the test fails."""

LATE_START = 24
"""The camera frame at whose time the late clip starts, so 0.8 s."""

OpenPage = Callable[[FastAPI], Page]


@pytest.fixture(scope="module")
def chrome() -> Iterator[Browser]:
    # One Chrome per module and not per session: while Playwright runs, its event loop would
    # break any later test in the same process that starts one.
    expect.set_options(timeout=WAIT_MS)
    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(
                channel="chrome",
                args=["--autoplay-policy=no-user-gesture-required"],  # the reel page plays itself
            )
        except PlaywrightError as error:
            if "is not found at" not in error.message or os.environ.get("CI"):
                raise
            pytest.skip("Google Chrome isn't installed")
        yield browser
        browser.close()


@pytest.fixture
def open_page(chrome: Browser) -> Iterator[OpenPage]:
    """Serves an app on a free port and opens its page. Fails the test on a JavaScript error."""
    context = chrome.new_context(viewport={"width": 1400, "height": 1000})
    context.set_default_timeout(WAIT_MS)
    running: list[tuple[uvicorn.Server, threading.Thread]] = []
    errors: list[str] = []

    def open_(app: FastAPI) -> Page:
        # Bound here, so the port is taken before the server starts and Chrome can connect.
        listener = socket.create_server(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, args=([listener],), daemon=True)
        thread.start()
        running.append((server, thread))
        page = context.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda message: errors.extend(_console_errors(message)))
        page.goto(f"http://127.0.0.1:{listener.getsockname()[1]}/")
        return page

    try:
        yield open_
        context.close()
    finally:
        for server, thread in running:
            server.should_exit = True
            thread.join(timeout=10)
    assert errors == [], "the page logged JavaScript errors"
    assert not any(thread.is_alive() for _, thread in running), "the server didn't stop"


def _console_errors(message: ConsoleMessage) -> list[str]:
    # Chrome asks every site for a favicon, and the studio has none.
    if message.type != "error" or message.location["url"].endswith("/favicon.ico"):
        return []
    return [f"{message.text} ({message.location['url']})"]


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_browser_clip(tmp_path_factory.mktemp("clip") / "clip.mp4")


@pytest.fixture(scope="module")
def late_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The same pictures at the same contract times, but the file's clock starts before them."""
    return make_browser_clip(tmp_path_factory.mktemp("late") / "clip.mp4", LATE_START)


@pytest.fixture
def frames(tmp_path: Path) -> Path:
    path = tmp_path / f"{VIDEO_ID}.frames.parquet"
    FRAMES.write(frames_table(TIMES), path)
    return path


@pytest.fixture
def labels(tmp_path: Path) -> Path:
    """A labels folder that holds rally gold and nothing else."""
    folder = tmp_path / "labels" / GOLD
    folder.mkdir(parents=True)
    (folder / "v1.json").write_text(gold_labels())
    return tmp_path / "labels"


@pytest.fixture
def r2(tmp_path: Path) -> FolderStore:
    return FolderStore(tmp_path / "r2")


class Picture:
    """Where the video's picture is on the page, found by its two markers in a screenshot.

    The page's own arithmetic for a click isn't used, so a page that got it wrong would fail.
    Make this before the first mark, while nothing is drawn over the markers.
    """

    def __init__(self, page: Page) -> None:
        self.page = page
        self.stage = page.locator("#stage")
        shot = self._screenshot()
        (a, seen_a), (b, seen_b) = (
            (np.array(centre), _centre_of(shot, colour)) for centre, colour in MARKERS.items()
        )
        self.scale = (seen_b - seen_a) / (b - a)
        self.offset = seen_a - a * self.scale

    def frame(self) -> int:
        """The index of the frame on screen, read from where its ball is."""
        x, _ = (_centre_of(self._screenshot(), BALL_COLOUR) - self.offset) / self.scale
        return round((x - BALL_START) / BALL_STEP)

    def _screenshot(self) -> np.ndarray:
        self.page.evaluate("document.querySelector('#stage img').decode()")  # waits for the load
        shot = cv2.imdecode(np.frombuffer(self.stage.screenshot(), np.uint8), cv2.IMREAD_COLOR)
        assert shot is not None
        return np.asarray(shot)[:, :, ::-1]  # BGR to RGB

    def click(self, x: float, y: float) -> None:
        """Click on a point given in video pixels."""
        box = self.stage.bounding_box()
        assert box is not None
        left, top = np.array([x, y]) * self.scale + self.offset
        self.page.mouse.click(box["x"] + left, box["y"] + top)


def _centre_of(image: np.ndarray, colour: tuple[int, int, int]) -> np.ndarray:
    """The centre of the area painted in `colour`, as (x, y) from the picture's top left."""
    near = np.abs(image.astype(int) - colour).max(axis=2) < 60
    assert near.any(), f"no {colour} marker on the page"
    ys, xs = np.nonzero(near)
    return np.array([xs.mean() + 0.5, ys.mean() + 0.5])


def frame_in(video: Locator) -> int:
    """The index of the frame a <video> shows, read from where its ball is. The page's clock isn't
    used, so a page that reads or sets it wrongly fails."""
    video.evaluate(
        """v => new Promise(done => {
          const check = () => (v.seeking || v.readyState < 2 ? setTimeout(check, 10) : done());
          check();
        })"""
    )
    row = video.evaluate(
        """v => {
          const c = document.createElement("canvas");
          [c.width, c.height] = [v.videoWidth, v.videoHeight];
          const ctx = c.getContext("2d");
          ctx.drawImage(v, 0, 0);
          return [...ctx.getImageData(0, 28, c.width, 1).data];
        }"""
    )
    line = np.array(row, dtype=np.uint8).reshape(1, -1, 4)[:, :, :3]
    x, _ = _centre_of(line, BALL_COLOUR)
    return round((x - BALL_START) / BALL_STEP)


def assert_same_point(saved: Sequence[float], clicked: Sequence[float]) -> None:
    assert math.dist(saved, clicked) <= WITHIN_A_PIXEL, f"saved {saved}, clicked {clicked}"


def test_rally_page_saves_a_game_and_a_rally(open_page, clip, tmp_path, r2):
    labels = tmp_path / "labels"
    page = open_page(create_app(clip, VIDEO_ID, "marti", labels, store=r2))
    expect(page.locator("#status")).to_contain_text("No saved labels yet")
    page.wait_for_function("document.getElementById('video').readyState >= 1")
    row = page.locator("#rallies tbody tr td")

    def seek(share: float) -> None:
        box = page.locator("#timeline").bounding_box()
        assert box is not None
        page.mouse.click(box["x"] + share * box["width"], box["y"] + box["height"] / 2)

    seek(0.1)
    page.keyboard.press("g")
    expect(page.locator(".game-card")).to_contain_text("open")
    seek(0.2)
    page.keyboard.press("s")
    page.keyboard.press("3")
    page.keyboard.press("l")
    seek(0.6)
    page.keyboard.press("e")
    page.keyboard.press("b")
    expect(row.nth(2)).to_have_text("p3")
    expect(row.nth(3)).to_have_text("left")
    expect(row.nth(5)).to_have_text("B")
    seek(0.9)
    page.keyboard.press("Shift+G")
    expect(page.locator(".game-card")).to_contain_text("cut off")

    page.locator("#save").click()
    expect(page.locator("#status")).to_contain_text("Saved v1")

    saved = load(RallyLabels, labels / GOLD / "v1.json")
    (game,) = saved.games
    (rally,) = game.rallies
    marked = [game.start_t, rally.start_t, rally.end_t, game.end_t]
    # The timeline is about 800 screen pixels for 2 s, so a click is good to a few milliseconds.
    assert marked == pytest.approx([share * DURATION for share in (0.1, 0.2, 0.6, 0.9)], abs=0.01)
    assert not game.finished
    assert (rally.serve.server, rally.serve.side, rally.winner_team) == ("p3", "left", "B")


def test_rally_page_marks_the_rally_for_serve(open_page, clip, tmp_path, r2):
    labels = tmp_path / "labels"
    page = open_page(create_app(clip, VIDEO_ID, "marti", labels, store=r2))
    expect(page.locator("#status")).to_contain_text("No saved labels yet")
    page.wait_for_function("document.getElementById('video').readyState >= 1")
    rows = page.locator("#rallies tbody tr")

    def seek(share: float) -> None:
        box = page.locator("#timeline").bounding_box()
        assert box is not None
        page.mouse.click(box["x"] + share * box["width"], box["y"] + box["height"] / 2)

    seek(0.1)
    page.keyboard.press("g")
    for start, keys in ((0.2, "1rf"), (0.5, "3rf")):
        seek(start)
        for key in f"s{keys}":
            page.keyboard.press(key)
        seek(start + 0.2)
        page.keyboard.press("e")
        page.keyboard.press("b")
    seek(0.9)
    page.keyboard.press("Shift+G")

    # The second rally can't be one, so the page says so and F takes the mark off again.
    page.keyboard.press("ArrowUp")
    page.keyboard.press("ArrowDown")
    expect(page.locator("#notes")).to_contain_text("Only a game's first rally")
    page.keyboard.press("f")
    expect(page.locator("#notes")).to_have_text("")
    expect(rows.nth(0).locator("td").nth(4)).to_have_text("for serve")
    expect(rows.nth(1).locator("td").nth(4)).to_have_text("0-0-2")

    page.locator("#save").click()
    expect(page.locator("#status")).to_contain_text("Saved v1")
    page.reload()
    expect(rows.nth(0).locator("td").nth(4)).to_have_text("for serve")
    page.locator("#save").click()
    expect(page.locator("#status")).to_contain_text("Saved v2")
    (game,) = load(RallyLabels, labels / GOLD / "v2.json").games
    assert [r.rally_for_serve for r in game.rallies] == [True, False]
    assert [r.winner_team for r in game.rallies] == ["B", "B"]


def test_rally_page_saves_the_time_of_the_picture_on_screen(open_page, late_clip, tmp_path, r2):
    """Every mark on a clip that starts late is the contract time of the picture it was made on,
    and selecting a saved rally shows that picture again."""
    labels = tmp_path / "labels"
    page = open_page(create_app(late_clip, VIDEO_ID, "marti", labels, store=r2))
    expect(page.locator("#status")).to_contain_text("No saved labels yet")
    page.wait_for_function("document.getElementById('video').readyState >= 1")
    video = page.locator("#video")
    shown = []

    def mark(share: float, *keys: str) -> None:
        box = page.locator("#timeline").bounding_box()
        assert box is not None
        page.mouse.click(box["x"] + share * box["width"], box["y"] + box["height"] / 2)
        shown.append(frame_in(video))
        for key in keys:
            page.keyboard.press(key)

    mark(0.1, "g")
    mark(0.3, "s", "3", "l")
    mark(0.6, "e", "b")
    mark(0.9, "Shift+G")
    page.locator("#save").click()
    expect(page.locator("#status")).to_contain_text("Saved v1")

    (game,) = load(RallyLabels, labels / GOLD / "v1.json").games
    (rally,) = game.rallies
    assert sorted(set(shown)) == shown, "the timeline didn't reach four different pictures"
    for marked, frame in zip(
        [game.start_t, rally.start_t, rally.end_t, game.end_t], shown, strict=True
    ):
        # A mark falls while its picture is on screen, so before the next one. Times are saved
        # to the millisecond.
        assert TIMES[frame] - 0.001 <= marked <= TIMES[frame + 1] + 0.001

    page.keyboard.press("ArrowUp")
    assert frame_in(video) == shown[1]


def test_rally_page_never_marks_before_the_first_picture(open_page, late_clip, tmp_path, r2):
    page = open_page(create_app(late_clip, VIDEO_ID, "marti", tmp_path / "labels", store=r2))
    expect(page.locator("#status")).to_contain_text("No saved labels yet")
    page.wait_for_function("document.getElementById('video').readyState >= 1")
    page.keyboard.press("g")  # the video hasn't moved, so its own clock is still at 0
    expect(page.locator(".game-card")).to_contain_text("0:00")


def test_rally_page_takes_no_marks_until_the_session_has_loaded(open_page, late_clip, tmp_path, r2):
    """Until then the page doesn't know when the first picture is."""
    page = open_page(create_app(late_clip, VIDEO_ID, "marti", tmp_path / "labels", store=r2))
    held = []
    page.route("**/api/session", held.append)
    page.reload()
    page.wait_for_function("document.getElementById('video').readyState >= 1")
    page.keyboard.press("g")
    expect(page.locator(".game-card")).to_have_count(0)
    held[0].continue_()
    expect(page.locator("#status")).to_contain_text("No saved labels yet")
    page.keyboard.press("g")
    expect(page.locator(".game-card")).to_have_count(1)


def test_rally_page_warns_that_a_saved_file_may_be_on_the_old_clock(
    open_page, clip, late_clip, labels, r2
):
    """Editing a file saved before K20 was fixed would mix two clocks in one version."""
    status = open_page(create_app(late_clip, VIDEO_ID, "marti", labels, store=r2)).locator(
        "#status"
    )
    expect(status).to_contain_text("Loaded v1. This video starts 0.80 s late")
    expect(status).to_have_class("error")
    status = open_page(create_app(clip, VIDEO_ID, "marti", labels, store=r2)).locator("#status")
    expect(status).to_have_text("Loaded v1.")


@pytest.mark.parametrize("silver", [False, True], ids=["gold", "silver"])
def test_events_page_plays_and_marks_on_the_frames_clock(
    open_page, late_clip, frames, labels, r2, silver
):
    write_draft(labels, draft(TIMES, dropped=0))
    app = create_app(
        late_clip,
        VIDEO_ID,
        "marti",
        labels,
        mode="events",
        frames=frames,
        store=r2,
        silver=silver,
        split="train",
    )
    page = open_page(app)
    start = 5 if silver else KEPT.index(6)  # the first rally's start, in the draft or in gold
    frame_no, video = page.locator("#frame-no"), page.locator("#video")
    expect(frame_no).to_have_text(f"frame {start}")
    picture = Picture(page)
    page.wait_for_function("document.getElementById('video').readyState >= 1")

    # Seeking the video to the frame shown, as every paused step does.
    page.keyboard.press("ArrowRight")
    expect(frame_no).to_have_text(f"frame {start + 1}")
    page.wait_for_function("document.getElementById('video').currentTime > 0")
    # Chrome can round a seek to a frame's exact time down onto the frame before it.
    assert frame_in(video) in (start, start + 1)

    # Moving a rally's start while playing, then pausing on the exact frame. The slowest speed
    # leaves room to press both keys before the clip ends.
    page.keyboard.press("[")
    page.keyboard.press("[")
    with page.expect_request("**/api/boundary") as sent:
        page.keyboard.press("Space")
        # Wait until it really plays: a pause before that makes Chrome log an error.
        page.wait_for_function(
            "from => document.getElementById('video').currentTime > from + 0.05",
            arg=video.evaluate("v => v.currentTime"),
        )
        before = frame_in(video)
        page.keyboard.press("s")
    after = frame_in(video)
    sent_t = sent.value.post_data_json["t"]
    assert TIMES[before] - 0.001 <= sent_t <= TIMES[after + 1] + 0.001
    with page.expect_response("**/api/snap*") as snapped:
        page.keyboard.press("Space")
    snapped_to = snapped.value.json()["frame"]
    expect(page.locator("#frame")).to_have_attribute("src", re.compile(rf"/{snapped_to}$"))
    expect(page.locator("#stage")).not_to_have_class("playing")
    paused_on = picture.frame()
    expect(frame_no).to_have_text(f"frame {paused_on}")
    assert paused_on >= after


def test_events_page_saves_a_hit_and_a_bounce(open_page, clip, frames, labels, r2):
    page = open_page(
        create_app(clip, VIDEO_ID, "marti", labels, mode="events", frames=frames, store=r2)
    )
    start = KEPT.index(6)  # the first gold serve, at 0.2 s
    frame_no, marks = page.locator("#frame-no"), page.locator("#current tbody tr")
    expect(frame_no).to_have_text(f"frame {start}")
    picture = Picture(page)

    page.keyboard.press("ArrowRight")
    expect(frame_no).to_have_text(f"frame {start + 1}")
    page.keyboard.press("h")
    page.keyboard.press("1")
    expect(marks).to_have_count(1)

    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    expect(frame_no).to_have_text(f"frame {start + 3}")
    page.keyboard.press("b")
    expect(page.locator("#hint")).to_be_visible()
    assert picture.frame() == start + 3
    picture.click(*FLOOR_POINTS["p3"])
    expect(marks).to_have_count(2)

    page.locator("#save").click()
    expect(page.locator("#status")).to_contain_text("Saved v1")

    log = load(EventLog, labels / f"gold-events/{VIDEO_ID}/marti/v1.json")
    hit, bounce = log.games[0].rallies[0].events
    assert isinstance(hit, Hit) and isinstance(bounce, Bounce)
    assert (hit.frame, hit.player) == (start + 1, "p1")
    assert bounce.frame == start + 3
    assert [hit.t, bounce.t] == pytest.approx([TIMES[hit.frame], TIMES[bounce.frame]])
    assert bounce.image_xy is not None
    assert_same_point(bounce.image_xy, FLOOR_POINTS["p3"])


def test_events_page_reviews_a_silver_draft_without_asking_for_a_winner(
    open_page, clip, frames, tmp_path, r2
):
    labels = tmp_path / "labels"
    write_draft(labels, draft(TIMES, dropped=0))
    app = create_app(
        clip,
        VIDEO_ID,
        "robby",
        labels,
        mode="events",
        frames=frames,
        store=r2,
        silver=True,
        split="train",
    )
    page = open_page(app)
    status, states = page.locator("#status"), page.locator("#rallies tbody tr td:last-child")
    expect(page.locator("#who")).to_contain_text("silver, from Claude's draft")
    expect(status).to_contain_text("Draft v1. 6 items to check")
    expect(page.locator("#current tbody tr")).to_have_count(3)
    expect(page.get_by_text("winner", exact=False).locator("visible=true")).to_have_count(0)
    page.keyboard.press("w")
    page.keyboard.press("a")
    expect(status).to_contain_text("Silver labels have no winner")

    # J, then Enter for each rally's start, end and end reason. Enter also jumps to the next.
    page.keyboard.press("j")
    for left in (5, 4, 3, 2, 1, 0):
        page.keyboard.press("Enter")
        expect(page.locator("#left")).to_have_text(f"{left} to check")
        page.wait_for_timeout(300)  # the jump to the next item follows the check
    expect(states).to_have_text(["reviewed", "reviewed"])

    page.locator("#save").click()
    expect(status).to_contain_text("Saved v1")
    expect(status).to_contain_text("2 of 2 rallies reviewed")
    rallies = load(EventLog, labels / SILVER / "v1.json").games[0].rallies
    assert [(r.winner_team, r.end_reason) for r in rallies] == [(None, "net"), (None, "out")]


def test_foot_page_saves_a_visible_foot_and_a_hidden_player(open_page, clip, frames, labels, r2):
    page = open_page(
        create_app(
            clip, VIDEO_ID, "marti", labels, mode="feet", frames=frames, store=r2, split="dev"
        )
    )
    status, view = page.locator("#status"), page.locator("#view")
    expect(status).to_have_text("Version 0 loaded.")
    page.locator("#frames li").last.click()  # the first serve frame is before the dropped ones
    expect(view).to_contain_text("2 of 2")
    picture = Picture(page)
    shown = picture.frame()

    picture.click(*FLOOR_POINTS["p2"])
    expect(view).to_contain_text("1 of 4 marked")
    page.keyboard.press("h")
    expect(view).to_contain_text("2 of 4 marked (hidden)")

    page.locator("#save").click()
    expect(status).to_contain_text("Saved version 1")

    visible, hidden = FOOT_LABELS.read(labels / f"feet/{VIDEO_ID}/marti/v1.parquet").to_pylist()
    assert visible["status"] == "visible"
    assert_same_point((visible["x"], visible["y"]), FLOOR_POINTS["p2"])
    assert (hidden["status"], hidden["x"], hidden["y"]) == ("hidden", None, None)
    assert [visible["frame"], hidden["frame"]] == [shown, shown]
    assert [visible["t"], hidden["t"]] == pytest.approx([TIMES[shown]] * 2)


def open_named(open_page: OpenPage, clip: Path, frames: Path, labels: Path, r2: FolderStore):
    app = create_app(
        clip,
        VIDEO_ID,
        "marti",
        labels,
        mode="named_feet",
        frames=frames,
        store=r2,
        split="dev",
        count=4,
    )
    page = open_page(app)
    expect(page.locator("#status")).to_have_text("Version 0 loaded.")
    return page


@pytest.fixture
def named_page(open_page: OpenPage, clip: Path, frames: Path, labels: Path, r2: FolderStore):
    return open_named(open_page, clip, frames, labels, r2)


@pytest.fixture
def named_late_page(
    open_page: OpenPage, late_clip: Path, frames: Path, labels: Path, r2: FolderStore
):
    return open_named(open_page, late_clip, frames, labels, r2)


def mark_all_four(page: Page, picture: Picture, hidden: str | None = None) -> None:
    """Mark p1 to p4 where the clip draws them, and `hidden` with H."""
    for count, (player, foot) in enumerate(FLOOR_POINTS.items(), start=1):
        page.keyboard.press(player[1])
        expect(page.locator("#players .picked")).to_have_text(player)
        if player == hidden:
            page.keyboard.press("h")
        else:
            picture.click(*foot)
        expect(page.locator("#view")).to_contain_text(f"{count} of 4 marked")


def test_named_foot_page_saves_all_four_players(named_page, labels):
    picture = Picture(named_page)
    shown = picture.frame()
    mark_all_four(named_page, picture, hidden="p2")

    named_page.locator("#save").click()
    expect(named_page.locator("#status")).to_contain_text("Saved version 1: 1 of 4 frames")

    table = NAMED_FOOT_LABELS.read(labels / f"named_feet/{VIDEO_ID}/marti/v1.parquet")
    rows = {row["player_id"]: row for row in table.to_pylist()}
    assert list(rows) == ["p1", "p2", "p3", "p4"]
    assert (rows["p2"]["status"], rows["p2"]["x"], rows["p2"]["y"]) == ("hidden", None, None)
    for player in ("p1", "p3", "p4"):
        row = rows[player]
        assert row["status"] == "visible"
        assert_same_point((row["x"], row["y"]), FLOOR_POINTS[player])
    assert [row["frame"] for row in rows.values()] == [shown] * 4
    assert [row["t"] for row in rows.values()] == pytest.approx([TIMES[shown]] * 4)


def test_named_foot_clip_stays_hidden_until_play_is_pressed(named_page):
    clip = named_page.locator("#clip")
    named_page.wait_for_function("document.getElementById('clip').readyState >= 1")
    expect(clip).to_be_hidden()
    named_page.locator("#play").click()
    expect(clip).to_be_visible()
    named_page.wait_for_function("document.getElementById('clip').currentTime > 0")
    named_page.keyboard.press("Escape")
    expect(clip).to_be_hidden()


def test_named_foot_clip_plays_around_the_frame_shown(named_late_page):
    page, around = named_late_page, 0.15
    # 2 s either side is longer than the clip, so play a shorter time around the frame.
    script = (STATIC / "named_feet.js").read_text().replace("PLAY_S = 2;", f"PLAY_S = {around};")
    assert f"PLAY_S = {around};" in script
    page.route("**/static/named_feet.js", lambda route: route.fulfill(body=script))
    page.reload()
    expect(page.locator("#status")).to_have_text("Version 0 loaded.")
    shown = Picture(page).frame()
    page.wait_for_function("document.getElementById('clip').readyState >= 1")
    page.evaluate(
        """() => {
          const clip = document.getElementById("clip");
          clip.addEventListener("seeking", () => (window.from = clip.currentTime), {once: true});
        }"""
    )
    page.locator("#play").click()
    page.wait_for_function("window.from !== undefined && document.getElementById('clip').hidden")
    first = camera_t(LATE_START)
    assert page.evaluate("window.from") == pytest.approx(first + TIMES[shown] - around, abs=0.04)
    # The page checks the time about 4 times a second, so it can stop a little late, never early.
    assert page.evaluate("document.getElementById('clip').currentTime") >= (
        first + TIMES[shown] + around
    )


def test_reel_page_plays_the_clip_it_was_given(open_page, late_clip, tmp_path):
    first, last = KEPT.index(30), KEPT.index(42)
    clip = Clip(
        id="g1_p1_c1",
        rally_id="g1_r1",
        start_t=TIMES[first],
        end_t=TIMES[last],
        reasons=["winner"],
        score=1.0,
    )
    reel = Reel(game_id="g1", player_id="p1", clips=[clip], mp4=None)
    html = write_player_page(
        reel, "/video", tmp_path / "reel.html", first_timestamp=first_timestamp(late_clip)
    )
    app = FastAPI()
    app.get("/")(lambda: FileResponse(html))
    app.get("/video")(lambda: FileResponse(late_clip, media_type="video/mp4"))

    page = open_page(app)
    video = page.locator("#player")
    page.wait_for_function("document.getElementById('player').currentTime > 0")
    assert frame_in(video) >= first
    expect(page.locator("#status")).to_have_text("Reel finished.")
    # The page checks the time about 4 times a second, so it can stop a little late, never early.
    assert frame_in(video) >= last


def test_named_foot_crops_show_a_player_who_is_hidden_in_another_frame(named_page):
    picture = Picture(named_page)
    mark_all_four(named_page, picture, hidden="p2")
    named_page.keyboard.press("Enter")
    expect(named_page.locator("#view")).to_contain_text("2 of 4 · 0 of 4 marked")
    mark_all_four(named_page, picture)
    named_page.keyboard.press("Enter")
    expect(named_page.locator("#view")).to_contain_text("3 of 4 · 0 of 4 marked")

    crops = named_page.locator("#crops figure")
    expect(crops).to_have_text(list(PLAYER_COLOURS))
    for index, (player, colour) in enumerate(PLAYER_COLOURS.items()):
        canvas = crops.nth(index).locator("canvas").element_handle()
        # The crop is drawn once its frame has loaded. Until then every pixel is clear.
        middle = "c => [...c.getContext('2d').getImageData(c.width / 2, c.height / 2, 1, 1).data]"
        try:
            named_page.wait_for_function(f"c => ({middle})(c)[3] > 0", arg=canvas)
        except PlaywrightTimeout:
            pytest.fail(f"the crop of {player} is empty")
        assert canvas.evaluate(middle)[:3] == pytest.approx(colour, abs=40), player


def test_calibrate_page_fits_and_saves_the_clicked_court(open_page, clip, frames, tmp_path, r2):
    cameras = tmp_path / "cameras"
    page = open_page(
        create_calibrate_app(clip, frames, CAMERA, VIDEO_ID, "marti", cameras, store=r2)
    )
    status, hint = page.locator("#status"), page.locator("#hint")
    expect(status).to_contain_text("No saved version yet")
    picture = Picture(page)
    court = clicks_body(noise_px=0.0)
    points = {**court["keypoints"], **court["net_tops"]}

    for name in (*FLOOR_KEYPOINTS, *COURT_LINES, *NET_TOPS):
        expect(hint).to_contain_text(name.replace("_", " "))
        if name in points:
            picture.click(*points[name])
        else:
            page.keyboard.press("s")
    expect(hint).to_contain_text("Every step is placed or skipped")

    page.locator("#fit").click()
    # The first fit in a process is the slowest step here, and CI shares its cores with Chrome.
    expect(status).to_contain_text("Held-back error", timeout=3 * WAIT_MS)
    expect(page.locator("#setup")).to_have_value("dtl_high")
    page.locator("#save").click()
    expect(status).to_contain_text("Saved v1")

    clicks = load(CameraClicks, cameras / CAMERA / "v1" / "clicks.json")
    saved = {**clicks.keypoints, **clicks.net_tops}
    assert set(saved) == set(points)
    for name, point in points.items():
        assert_same_point(saved[name], point)
    camera = load(CameraCalibration, cameras / CAMERA / "v1" / "camera.json")
    assert (camera.camera_id, camera.setup) == (CAMERA, "dtl_high")
