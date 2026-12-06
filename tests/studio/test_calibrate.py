"""Calibrate mode over HTTP, with the synthetic clip, a synthetic camera and the folder store.

No real footage. The clip is a top-down court with a ball that moves, so the median picture
has no ball and a single frame does. The clicks come from a synthetic down-the-line camera
scaled to the clip's 320x180, so they fit as a real camera's would.
"""

import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from dinkdata.contracts.camera_clicks import COURT_LINES, FLOOR_KEYPOINTS, NET_TOPS, CameraClicks
from dinkdata.contracts.catalog import CATALOG, CatalogRow
from dinkdata.contracts.common import load
from dinkdata.contracts.frames import FRAMES, FrameRow
from dinkdata.court.floor import court_lines_image, court_to_image, load_camera
from dinkdata.court.keypoints import COURT_LINE_ENDS, KEYPOINTS
from dinkdata.court.solver import line_centre, solve
from dinkdata.data.ingest import CATALOG_PATH
from dinkdata.data.r2 import RcloneError
from dinkdata.studio import calibrate
from dinkdata.studio.server import create_calibrate_app
from dinkdata.video.reader import VideoReader
from tests.court.cameras import BARREL, SETUPS, camera_json, looking_at
from tests.fixtures.folder_store import FolderStore
from tests.fixtures.make_clip import court_to_px

CAMERA = "c_5eed00000000ca01"
OTHER_CAMERA = "c_5eed00000000ca02"
VIDEO_ID = "v_5eed00000000ca11"
WIDTH, HEIGHT = 320, 180
SCALE = WIDTH / 1920
KEYPOINT_NAMES = [
    "near_left_corner",
    "near_right_corner",
    "near_kitchen_left",
    "near_kitchen_right",
    "far_kitchen_left",
    "far_kitchen_right",
    "near_kitchen_centre",
    "far_kitchen_centre",
]


def synthetic_camera():
    """The dtl_high synthetic camera, scaled from 1920x1080 to the clip's 320x180."""
    s = SETUPS["dtl_high"]
    full = looking_at(s["x"], s["y"], s["height"], s["target"], setup="dtl_high", **BARREL)
    record = camera_json(
        full.rotation, full.translation, 1000.0 * SCALE, BARREL["k1"], BARREL["k2"]
    )
    record["image_size"] = {"width": WIDTH, "height": HEIGHT}
    record["intrinsics"] = {"fx": 1000.0 * SCALE, "fy": 1000.0 * SCALE, "cx": 160, "cy": 90}
    from dinkdata.contracts.camera import CameraCalibration

    return CameraCalibration.model_validate(record)


def clicks_body(names=KEYPOINT_NAMES, setup: str | None = "dtl_high", seed=0, noise_px=0.1) -> dict:
    """What the page sends: the camera's projection of each named keypoint's line centre."""
    camera = synthetic_camera()
    rng = np.random.default_rng(seed)

    def project(name):
        x, y, h = KEYPOINTS[name]
        pixel = court_to_image(
            camera, np.array([[*line_centre((x, y)), h]]), video_size=(WIDTH, HEIGHT)
        )
        return [float(v) for v in pixel[0] + rng.normal(0, noise_px, 2)]

    body = {"keypoints": {n: project(n) for n in names}, "setup": setup}
    body["net_tops"] = {n: project(n) for n in ("net_top_left", "net_top_centre", "net_top_right")}
    return body


def line_points(lines, count=4, noise_px=0.1, seed=0) -> dict:
    """`count` clicks spread along each named line's centre, inside its part in view."""
    camera = synthetic_camera()
    rng = np.random.default_rng(seed)
    points = {}
    for name in lines:
        a, b = (np.array(line_centre(p)) for p in COURT_LINE_ENDS[name])
        steps = np.linspace(0.0, 1.0, 64)[:, None]
        pixels = court_to_image(camera, a + steps * (b - a), video_size=(WIDTH, HEIGHT))
        x, y = pixels[:, 0], pixels[:, 1]
        seen = np.flatnonzero((x >= 1) & (x <= WIDTH - 1) & (y >= 1) & (y <= HEIGHT - 1))
        picks = np.linspace(seen[0], seen[-1], count).round().astype(int)
        clicked = pixels[picks] + rng.normal(0, noise_px, (count, 2))
        points[name] = [[float(u), float(v)] for u, v in clicked]
    return points


@pytest.fixture
def frames(synthetic_clip, tmp_path):
    with VideoReader(synthetic_clip) as reader:
        times = [float(t) for t in reader.times]
    rows = [FrameRow(frame=i, t=t, dropped_before=0, duplicate=False) for i, t in enumerate(times)]
    path = tmp_path / f"{VIDEO_ID}.frames.parquet"
    FRAMES.write(FRAMES.table(rows), path)
    return path


@pytest.fixture
def cameras(tmp_path):
    return tmp_path / "cameras"


@pytest.fixture
def r2(tmp_path):
    return FolderStore(tmp_path / "r2")


def make_app(synthetic_clip, frames, cameras, store, camera_id=CAMERA):
    return create_calibrate_app(
        synthetic_clip, frames, camera_id, VIDEO_ID, "robby", cameras, store=store
    )


@pytest.fixture
def client(synthetic_clip, frames, cameras, r2):
    return TestClient(make_app(synthetic_clip, frames, cameras, r2))


def picture(response) -> np.ndarray:
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    return np.asarray(image)[:, :, ::-1]  # BGR to RGB


def is_ball(rgb: np.ndarray) -> bool:
    """The clip's ball is yellow (255, 230, 0) on a green court (60, 120, 60)."""
    r, g, b = (int(v) for v in rgb)
    return r > 160 and g > 150 and b < 120


def test_the_page_and_its_files_load(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "calibrate.js" in page.text
    assert client.get("/static/calibrate.js").status_code == 200
    assert client.get("/static/calibrate.css").status_code == 200


def test_the_session_names_the_camera_video_and_sampled_frames(client):
    session = client.get("/api/session").json()
    assert session["camera_id"] == CAMERA
    assert session["video_id"] == VIDEO_ID
    assert (session["width"], session["height"]) == (WIDTH, HEIGHT)
    assert session["frames"] == calibrate.sample_frames(60)
    assert len(session["frames"]) == calibrate.SAMPLES
    assert session["frames"][0] == 0 and session["frames"][-1] == 59
    assert session["median_url"] == f"/api/picture/{CAMERA}/{VIDEO_ID}/median"
    assert session["frame_url"] == f"/api/picture/{CAMERA}/{VIDEO_ID}/frame"
    assert session["versions"] == []
    assert session["r2"] == {"on": True}
    points = [p["name"] for p in session["diagram"]["points"]]
    assert points[:12] == list(FLOOR_KEYPOINTS)
    assert points[12:] == list(NET_TOPS)
    assert session["diagram"]["setups"] == ["dtl_low", "dtl_high", "diagonal"]


def test_the_page_asks_for_keypoints_then_3_to_5_points_per_line_then_net_tops(client):
    diagram = client.get("/api/session").json()["diagram"]
    assert diagram["order"] == [*FLOOR_KEYPOINTS, *COURT_LINES, *NET_TOPS]
    assert set(diagram["lines"]) == set(COURT_LINES)
    assert diagram["line_points"] == {"min": 3, "max": 5}


def test_the_median_picture_has_no_ball_and_a_single_frame_does(client):
    session = client.get("/api/session").json()
    median = picture(client.get(session["median_url"]))
    assert median.shape == (HEIGHT, WIDTH, 3)
    for index in (0, 30, 59):
        single = picture(client.get(f"{session['frame_url']}/{index}"))
        t = index / 59  # the clip's own drawing parameter, not a time
        x, y = court_to_px(10 + 4 * t, 40 - 25 * t)
        assert is_ball(single[y, x])
        assert not is_ball(median[y, x])


def test_a_frame_outside_the_video_is_404(client):
    assert client.get(f"/api/picture/{CAMERA}/{VIDEO_ID}/frame/60").status_code == 404


def test_two_cameras_never_get_each_others_picture(synthetic_clip, frames, cameras, r2):
    first = TestClient(make_app(synthetic_clip, frames, cameras, r2, CAMERA))
    second = TestClient(make_app(synthetic_clip, frames, cameras, r2, OTHER_CAMERA))
    a, b = first.get("/api/session").json(), second.get("/api/session").json()
    assert a["median_url"] != b["median_url"]
    assert a["frame_url"] != b["frame_url"]
    assert first.get(b["median_url"]).status_code == 404
    assert second.get(a["median_url"]).status_code == 404
    assert first.get(f"{b['frame_url']}/0").status_code == 404
    other_video = f"/api/picture/{CAMERA}/v_5eed00000000ca12/median"
    assert first.get(other_video).status_code == 404


def test_a_fit_returns_errors_the_worst_keypoints_and_the_fitted_court(client):
    response = client.post("/api/fit", json=clicks_body())
    assert response.status_code == 200, response.text
    fit = response.json()
    assert set(fit["held_back_px"]) == set(KEYPOINT_NAMES)
    assert fit["error_px"] == pytest.approx(np.mean(list(fit["held_back_px"].values())))
    assert fit["error_px"] < 1.0
    errors = fit["held_back_px"]
    assert fit["worst"] == sorted(errors, key=errors.get, reverse=True)[:3]
    assert set(fit["lines"]) == {
        "far_baseline",
        "near_baseline",
        "left_sideline",
        "right_sideline",
        "far_kitchen_line",
        "near_kitchen_line",
        "far_centre_line",
        "near_centre_line",
    }
    assert all(len(points) == calibrate.LINE_SAMPLES for points in fit["lines"].values())
    near = [p for p in fit["lines"]["near_kitchen_line"] if p is not None]
    assert len(near) == calibrate.LINE_SAMPLES
    assert len([p for p in fit["net"] if p is not None]) > 2
    assert fit["fitted"]["near_left_corner"] == pytest.approx(
        clicks_body()["keypoints"]["near_left_corner"], abs=1.0
    )
    assert fit["warnings"] == []


def test_the_overlay_draws_line_centres_not_boundaries(client):
    fit = client.post("/api/fit", json=clicks_body(noise_px=0.0)).json()
    camera = synthetic_camera()
    drawn = np.array(fit["lines"]["near_baseline"], dtype=float)
    # The near baseline's centre is 1 in inside the court, at y = 44 - 1/12 ft, from the left
    # sideline's centre to the right one's.
    x = np.linspace(1 / 12, 20 - 1 / 12, calibrate.LINE_SAMPLES)
    floor = np.column_stack([x, np.full_like(x, 44 - 1 / 12)])
    centre = court_to_image(camera, floor, video_size=(WIDTH, HEIGHT))
    boundary = court_lines_image(camera, video_size=(WIDTH, HEIGHT))["near_baseline"]
    to_centre = np.linalg.norm(drawn - centre, axis=1)
    to_boundary = np.linalg.norm(drawn - boundary, axis=1)
    assert np.max(to_centre) < 0.05
    assert np.min(to_boundary) > 0.3


def test_a_fit_with_too_few_keypoints_is_refused_with_a_page_message(client):
    body = clicks_body(names=KEYPOINT_NAMES[:3])
    response = client.post("/api/fit", json=body)
    assert response.status_code == 422
    assert "at least 4 floor keypoints" in response.json()["errors"][0]


REFUSED_BY = list(calibrate.REFUSALS)


@pytest.mark.parametrize("refusal", REFUSED_BY, ids=[kind.__name__ for kind in REFUSED_BY])
def test_a_solver_refusal_shows_a_page_message_and_logs_the_cause(
    client, monkeypatch, caplog, refusal
):
    cause = "solver detail /private/var/cause.py line 7"

    def refuse(*_args, **_kwargs):
        raise refusal(cause)

    monkeypatch.setattr(calibrate, "solve", refuse)
    with caplog.at_level("WARNING"):
        response = client.post("/api/fit", json=clicks_body())
    assert response.status_code == 422
    assert response.json()["errors"] == [calibrate.REFUSALS[refusal]]
    assert cause not in response.text
    assert cause in caplog.text


def test_a_fit_suggests_the_setup_from_the_fitted_pose(client):
    fit = client.post("/api/fit", json=clicks_body(setup="dtl_low")).json()
    s = SETUPS["dtl_high"]
    assert fit["suggested"] == "dtl_high"
    assert fit["setup"] == "dtl_low"
    assert fit["height_ft"] == pytest.approx(s["height"], abs=0.2)
    assert fit["yaw_deg"] == pytest.approx(0.0, abs=1.0)


def test_a_fit_without_a_setup_uses_the_suggestion(client):
    body = clicks_body(setup=None)
    body["net_tops"] = {}
    response = client.post("/api/fit", json=body)
    assert response.status_code == 200, response.text
    fit = response.json()
    assert (fit["setup"], fit["suggested"]) == ("dtl_high", "dtl_high")
    # The suggestion is down the line, so the missing net tops get their warning.
    assert "net tops" in fit["warnings"][0]


def test_a_save_needs_a_setup(client, cameras, r2):
    response = client.post("/api/save", json=clicks_body(setup=None))
    assert response.status_code == 422
    assert response.json()["errors"] == [calibrate.NO_SETUP]
    assert not cameras.exists()
    assert r2.puts == []


def test_a_click_outside_the_picture_is_refused(client):
    body = clicks_body()
    body["keypoints"]["near_left_corner"] = [WIDTH + 5.0, 10.0]
    response = client.post("/api/fit", json=body)
    assert response.status_code == 422
    assert "outside" in response.json()["errors"][0]


def test_a_dtl_camera_with_no_net_tops_gets_a_warning(client):
    body = clicks_body()
    body["net_tops"] = {}
    fit = client.post("/api/fit", json=body).json()
    assert "net tops" in fit["warnings"][0]


def test_saves_write_valid_versions_locally_and_in_r2_and_never_overwrite(client, cameras, r2):
    first = client.post("/api/save", json={**clicks_body(), "single_frame": 30})
    assert first.status_code == 200, first.text
    assert first.json() == {
        "version": 1,
        "path": f"{CAMERA}/v1",
        "uploaded": True,
        "catalog_rows": 0,
    }
    v1 = {
        name: (cameras / CAMERA / "v1" / name).read_bytes()
        for name in ("camera.json", "clicks.json")
    }

    second = client.post("/api/save", json=clicks_body(setup="dtl_low", seed=1)).json()
    assert second["version"] == 2
    for name, data in v1.items():
        assert (cameras / CAMERA / "v1" / name).read_bytes() == data
        assert (r2.root / "cameras" / CAMERA / "v1" / name).read_bytes() == data

    camera = load_camera(CAMERA, root=cameras)
    assert (camera.version, camera.setup, camera.source) == (2, "dtl_low", "clicks")
    assert camera.reprojection_error_px > 0
    clicks = load(CameraClicks, cameras / CAMERA / "v2" / "clicks.json")
    assert (clicks.version, clicks.video_id, clicks.labeller) == (2, VIDEO_ID, "robby")
    assert clicks.frames == calibrate.sample_frames(60)
    first_clicks = load(CameraClicks, cameras / CAMERA / "v1" / "clicks.json")
    assert first_clicks.single_frame == 30
    assert set(first_clicks.keypoints) == set(KEYPOINT_NAMES)
    assert len(first_clicks.net_tops) == 3
    assert load_camera(CAMERA, 1, root=cameras).setup == "dtl_high"
    assert sorted(r2.puts) == sorted(
        f"cameras/{CAMERA}/v{n}/{name}" for n in (1, 2) for name in ("camera.json", "clicks.json")
    )
    assert client.get("/api/session").json()["versions"] == [1, 2]


def test_a_fit_with_line_points_on_some_lines_returns_the_fitted_court(client):
    lines = ("near_baseline", "left_sideline", "near_kitchen_line")
    response = client.post("/api/fit", json={**clicks_body(), "line_points": line_points(lines)})
    assert response.status_code == 200, response.text
    assert response.json()["error_px"] < 1.0


def test_saved_clicks_hold_the_line_points_by_name_and_refit_to_the_saved_camera(client, cameras):
    lines = line_points(("near_baseline", "right_sideline", "near_centre_line", "far_kitchen_line"))
    saved = client.post("/api/save", json={**clicks_body(), "line_points": lines})
    assert saved.status_code == 200, saved.text

    folder = cameras / CAMERA / "v1"
    record = json.loads((folder / "clicks.json").read_text())
    assert record["line_points"] == lines
    clicks = load(CameraClicks, folder / "clicks.json")
    camera = load_camera(CAMERA, 1, root=cameras)
    assert solve(clicks, setup="dtl_high").camera == camera


def test_a_save_numbers_after_versions_already_in_r2(client, cameras, r2):
    stray = r2.root / "cameras" / CAMERA / "v4" / "camera.json"
    stray.parent.mkdir(parents=True)
    stray.write_text("{}")
    assert client.post("/api/save", json=clicks_body()).json()["version"] == 5
    assert stray.read_text() == "{}"
    assert load_camera(CAMERA, root=cameras).version == 5


def test_a_save_takes_the_next_number_when_another_save_takes_it_first(client, cameras, r2):
    others = json.dumps({"someone": "else"})

    def another_mac_saves_v1(path: str) -> None:
        if path == f"cameras/{CAMERA}/v1/clicks.json":
            target = r2.root / path
            target.parent.mkdir(parents=True)
            target.write_text(others)
            r2.before_write = None

    r2.before_write = another_mac_saves_v1
    saved = client.post("/api/save", json=clicks_body()).json()
    assert saved["version"] == 2
    assert (r2.root / "cameras" / CAMERA / "v1" / "clicks.json").read_text() == others
    assert not (cameras / CAMERA / "v1").exists()
    assert load_camera(CAMERA, root=cameras).version == 2
    assert load(CameraClicks, cameras / CAMERA / "v2" / "clicks.json").version == 2


def test_a_refused_save_writes_nothing(client, cameras, r2):
    response = client.post("/api/save", json=clicks_body(names=KEYPOINT_NAMES[:3]))
    assert response.status_code == 422
    assert not cameras.exists()
    assert r2.puts == []


def test_a_save_that_r2_fails_before_the_claim_says_nothing_was_saved(client, cameras, r2):
    def offline(folder):
        raise RcloneError("no network")

    r2.files = offline
    response = client.post("/api/save", json=clicks_body())
    assert response.status_code == 502
    message = response.json()["errors"][0]
    assert "R2 didn't answer" in message
    assert "Nothing was saved" in message
    assert "no network" not in response.text
    assert not cameras.exists()
    assert r2.puts == []


@pytest.fixture
def read_only(cameras):
    """The camera's local folder, made read-only, and writable again after the test."""
    folder = cameras / CAMERA
    folder.mkdir(parents=True)
    folder.chmod(0o555)
    yield folder
    folder.chmod(0o755)


def test_a_local_write_that_fails_after_the_claim_says_r2_has_the_version(
    client, r2, read_only, caplog
):
    with caplog.at_level("WARNING"):
        response = client.post("/api/save", json=clicks_body())
    assert response.status_code == 502
    body = response.json()
    message = body["errors"][0]
    assert "R2 has v1" in message
    assert f"rclone copy r2:dinkdata/cameras/{CAMERA}/v1" in message
    assert "Nothing was saved" not in message
    assert "Permission denied" not in response.text
    assert "Permission denied" in caplog.text
    assert body["version"] == 1
    for name in ("clicks.json", "camera.json"):
        assert (r2.root / "cameras" / CAMERA / "v1" / name).is_file()
    assert not (read_only / "v1").exists()


@pytest.mark.parametrize("how", ["already there", "R2 fails"])
def test_a_second_file_that_fails_says_the_version_is_incomplete_in_r2(client, cameras, r2, how):
    def camera_fails(path: str) -> None:
        if path.endswith("camera.json"):
            if how == "R2 fails":
                raise RcloneError("connection reset")
            target = r2.root / path
            target.write_text("{}")

    r2.before_write = camera_fails
    response = client.post("/api/save", json=clicks_body())
    assert response.status_code == 502
    body = response.json()
    message = body["errors"][0]
    assert "v1 is incomplete in R2" in message
    assert "connection reset" not in response.text
    assert "already there" not in response.text
    assert "Nothing was saved" not in message
    assert body["version"] == 1
    assert not cameras.exists()
    # The claim writes clicks.json first, so the half-finished v1 is never read as a calibration.
    if how == "R2 fails":
        with pytest.raises(FileNotFoundError):
            load_camera(CAMERA, root=r2.root / "cameras")


def test_a_lone_clicks_json_is_never_loaded_as_a_calibration(client, cameras, r2):
    assert client.post("/api/save", json=clicks_body()).json()["version"] == 1
    half = cameras / CAMERA / "v2"
    half.mkdir()
    (half / "clicks.json").write_text((cameras / CAMERA / "v1" / "clicks.json").read_text())
    assert load_camera(CAMERA, root=cameras).version == 1
    with pytest.raises(FileNotFoundError):
        load_camera(CAMERA, 2, root=cameras)


def test_with_r2_off_a_failed_write_doesnt_blame_r2(synthetic_clip, frames, read_only):
    client = TestClient(make_app(synthetic_clip, frames, read_only.parent, None))
    response = client.post("/api/save", json=clicks_body())
    assert response.status_code == 500
    message = response.json()["errors"][0]
    assert "R2" not in message
    assert "Nothing was saved" in message
    assert "Permission denied" not in response.text


def test_with_r2_off_saves_number_after_the_local_versions(synthetic_clip, frames, cameras):
    client = TestClient(make_app(synthetic_clip, frames, cameras, None))
    assert client.get("/api/session").json()["r2"] == {"on": False}
    first = client.post("/api/save", json=clicks_body()).json()
    second = client.post("/api/save", json=clicks_body()).json()
    assert (first, second) == (
        {"version": 1, "path": f"{CAMERA}/v1", "uploaded": False, "catalog_rows": None},
        {"version": 2, "path": f"{CAMERA}/v2", "uploaded": False, "catalog_rows": None},
    )
    assert load_camera(CAMERA, root=cameras).version == 2


def test_a_bad_camera_id_or_labeller_stops_the_app(synthetic_clip, frames, cameras):
    with pytest.raises(ValueError, match="camera id"):
        create_calibrate_app(synthetic_clip, frames, "court3", VIDEO_ID, "robby", cameras)
    with pytest.raises(ValueError, match="handle"):
        create_calibrate_app(synthetic_clip, frames, CAMERA, VIDEO_ID, "Robby C", cameras)


def catalog_row(video_id: str, camera_id: str) -> CatalogRow:
    return CatalogRow(
        video_id=video_id,
        facility_id="f_5eed00000000ca21",
        camera_id=camera_id,
        uploaded_at=None,
        duration_s=60.0,
        fps_nominal=30.0,
        size_bytes=1000,
        setup=None,
        split="train",
        fetched=True,
        notes=None,
    )


def test_the_camera_s_first_catalog_video_is_picked_unless_another_is_asked_for():
    rows = [
        catalog_row("v_5eed00000000ca31", OTHER_CAMERA),
        catalog_row("v_5eed00000000ca32", CAMERA),
        catalog_row("v_5eed00000000ca33", CAMERA),
    ]
    assert calibrate.pick_video(rows, CAMERA) == "v_5eed00000000ca32"
    assert calibrate.pick_video(rows, CAMERA, "v_5eed00000000ca33") == "v_5eed00000000ca33"
    with pytest.raises(ValueError, match="isn't a video of camera"):
        calibrate.pick_video(rows, CAMERA, "v_5eed00000000ca31")
    with pytest.raises(ValueError, match="no video of camera"):
        calibrate.pick_video(rows, "c_5eed00000000ca03")


@pytest.mark.parametrize(
    ("count", "expected"), [(1, [0]), (3, [0, 1, 2]), (49, list(range(0, 49, 2)))]
)
def test_sampled_frames_spread_from_first_to_last(count, expected):
    assert calibrate.sample_frames(count) == expected


# ---- overlay rectangles and editing a saved version (#96) ----

WATERMARK = [250.0, 5.0, 315.0, 30.0]
LOGO = [5.0, 150.0, 60.0, 175.0]


def save_version(client, **extra) -> int:
    response = client.post("/api/save", json={**clicks_body(), **extra})
    assert response.status_code == 200, response.text
    return response.json()["version"]


def test_rectangles_are_saved_in_the_clicks_and_as_the_camera_s_overlay_masks(client, cameras):
    assert save_version(client, overlay_rects=[WATERMARK, LOGO]) == 1
    folder = cameras / CAMERA / "v1"
    clicks = load(CameraClicks, folder / "clicks.json")
    assert [list(r) for r in clicks.overlay_rects] == [WATERMARK, LOGO]
    camera = load_camera(CAMERA, 1, root=cameras)
    assert [[list(p) for p in mask] for mask in camera.overlay_masks] == [
        [[250, 5], [315, 5], [315, 30], [250, 30]],
        [[5, 150], [60, 150], [60, 175], [5, 175]],
    ]


def test_a_backwards_rectangle_is_refused(client, cameras):
    response = client.post("/api/save", json={**clicks_body(), "overlay_rects": [[60, 5, 10, 30]]})
    assert response.status_code == 422
    assert not cameras.exists()


def test_a_camera_with_no_versions_starts_empty(client):
    start = client.get("/api/session").json()["start"]
    assert start["from_version"] is None
    assert start["rects_from"] is None
    assert start["clicks"]["overlay_rects"] == []
    assert start["clicks"]["keypoints"] == {}


def test_a_new_start_copies_the_latest_version_s_rectangles_only(
    synthetic_clip, frames, cameras, r2, client
):
    save_version(client, overlay_rects=[WATERMARK])
    save_version(client, overlay_rects=[WATERMARK, LOGO], setup="dtl_low")
    fresh = TestClient(make_app(synthetic_clip, frames, cameras, r2))
    start = fresh.get("/api/session").json()["start"]
    assert start["from_version"] is None
    assert start["rects_from"] == 2
    assert start["clicks"]["overlay_rects"] == [WATERMARK, LOGO]
    assert start["clicks"]["keypoints"] == {}
    assert start["clicks"]["line_points"] == {}
    assert start["clicks"]["setup"] is None


def test_the_latest_rectangles_come_from_r2_when_this_mac_has_none(
    synthetic_clip, frames, tmp_path, r2, client
):
    save_version(client, overlay_rects=[LOGO])
    other_mac = tmp_path / "other-mac"
    fresh = TestClient(make_app(synthetic_clip, frames, other_mac, r2))
    start = fresh.get("/api/session").json()["start"]
    assert (start["rects_from"], start["clicks"]["overlay_rects"]) == (1, [LOGO])


def test_a_version_without_camera_json_is_not_the_latest(
    synthetic_clip, frames, cameras, r2, client
):
    save_version(client, overlay_rects=[LOGO])
    half = r2.root / "cameras" / CAMERA / "v2"
    half.mkdir()
    (half / "clicks.json").write_text((cameras / CAMERA / "v1" / "clicks.json").read_text())
    start = calibrate.starting_point(CAMERA, cameras=cameras, store=r2)
    assert not isinstance(start, calibrate.Refusal)
    assert start.rects_from == 1
    refusal = calibrate.starting_point(CAMERA, cameras=cameras, store=r2, from_version=2)
    assert isinstance(refusal, calibrate.Refusal)
    assert "no saved v2" in refusal.message


def test_an_unreadable_latest_version_falls_back_to_the_one_before(
    synthetic_clip, frames, cameras, r2, client, caplog
):
    save_version(client, overlay_rects=[LOGO])
    save_version(client, overlay_rects=[WATERMARK])
    (cameras / CAMERA / "v2" / "clicks.json").write_text('{"broken": true}')
    with caplog.at_level("WARNING"):
        start = calibrate.starting_point(CAMERA, cameras=cameras, store=r2)
    assert not isinstance(start, calibrate.Refusal)
    assert (start.rects_from, start.clicks.overlay_rects) == (1, [tuple(LOGO)])
    assert "v2" in caplog.text


def test_from_a_version_reloads_its_clicks_rectangles_and_setup_and_saves_the_next(
    synthetic_clip, frames, cameras, r2, client
):
    lines = line_points(("near_baseline", "left_sideline", "near_kitchen_line"))
    first = {
        **clicks_body(setup="dtl_low"),
        "line_points": lines,
        "overlay_rects": [WATERMARK, LOGO],
        "single_frame": 30,
    }
    assert client.post("/api/save", json=first).json()["version"] == 1
    assert save_version(client, overlay_rects=[LOGO]) == 2
    v1 = {n: (cameras / CAMERA / "v1" / n).read_bytes() for n in ("camera.json", "clicks.json")}

    start = calibrate.starting_point(CAMERA, cameras=cameras, store=r2, from_version=1)
    assert not isinstance(start, calibrate.Refusal)
    assert start.video_id == VIDEO_ID
    editing = TestClient(
        create_calibrate_app(
            synthetic_clip, frames, CAMERA, VIDEO_ID, "robby", cameras, store=r2, start=start
        )
    )
    session = editing.get("/api/session").json()
    loaded = session["start"]
    assert loaded["from_version"] == 1
    assert loaded["clicks"]["keypoints"] == first["keypoints"]
    assert loaded["clicks"]["net_tops"] == first["net_tops"]
    assert loaded["clicks"]["line_points"] == lines
    assert loaded["clicks"]["overlay_rects"] == [WATERMARK, LOGO]
    assert loaded["clicks"]["single_frame"] == 30
    assert loaded["clicks"]["setup"] == "dtl_low"

    # The page sends back what it loaded, with one rectangle moved.
    edited = {**loaded["clicks"], "overlay_rects": [WATERMARK, [5.0, 140.0, 70.0, 175.0]]}
    saved = editing.post("/api/save", json=edited)
    assert saved.status_code == 200, saved.text
    assert saved.json()["version"] == 3
    for name, data in v1.items():
        assert (cameras / CAMERA / "v1" / name).read_bytes() == data
        assert (r2.root / "cameras" / CAMERA / "v1" / name).read_bytes() == data
    v3 = load(CameraClicks, cameras / CAMERA / "v3" / "clicks.json")
    assert v3.keypoints == load(CameraClicks, cameras / CAMERA / "v1" / "clicks.json").keypoints
    assert [list(r) for r in v3.overlay_rects] == edited["overlay_rects"]
    assert load_camera(CAMERA, 3, root=cameras).setup == "dtl_low"


def test_from_a_version_only_in_r2_reads_it_from_r2(synthetic_clip, frames, tmp_path, r2, client):
    save_version(client, overlay_rects=[LOGO])
    start = calibrate.starting_point(
        CAMERA, cameras=tmp_path / "other-mac", store=r2, from_version=1
    )
    assert not isinstance(start, calibrate.Refusal)
    assert start.from_version == 1
    assert start.clicks.overlay_rects == [tuple(LOGO)]
    assert start.clicks.setup == "dtl_high"


def test_from_a_missing_version_is_a_clear_error(client, cameras, r2):
    none = calibrate.starting_point(CAMERA, cameras=cameras, store=r2, from_version=3)
    assert isinstance(none, calibrate.Refusal)
    assert none.message == f"{CAMERA} has no saved v3. It has no saved version yet."
    save_version(client)
    save_version(client)
    missing = calibrate.starting_point(CAMERA, cameras=cameras, store=r2, from_version=3)
    assert isinstance(missing, calibrate.Refusal)
    assert missing.message == f"{CAMERA} has no saved v3. Its saved versions are v1, v2."


def test_from_an_unreadable_version_shows_no_cause(client, cameras, r2, caplog):
    save_version(client)
    (cameras / CAMERA / "v1" / "clicks.json").write_text('{"secret": "/private/cause"}')
    with caplog.at_level("WARNING"):
        refusal = calibrate.starting_point(CAMERA, cameras=cameras, store=r2, from_version=1)
    assert isinstance(refusal, calibrate.Refusal)
    assert "v1" in refusal.message
    assert "secret" not in refusal.message
    assert "secret" in caplog.text


def test_from_a_version_r2_can_t_read_says_so(client, tmp_path, r2):
    save_version(client)

    def offline(folder):
        raise RcloneError("no network")

    r2.files = offline
    refusal = calibrate.starting_point(CAMERA, cameras=tmp_path / "x", store=r2, from_version=1)
    assert isinstance(refusal, calibrate.Refusal)
    assert "R2 didn't answer" in refusal.message
    assert "no network" not in refusal.message


def test_from_a_version_of_another_image_size_stops_the_app(
    synthetic_clip, frames, cameras, r2, client
):
    save_version(client)
    start = calibrate.starting_point(CAMERA, cameras=cameras, store=r2, from_version=1)
    assert not isinstance(start, calibrate.Refusal)
    bigger = start.model_copy(update={"image_size": (640, 360)})
    with pytest.raises(ValueError, match="640x360"):
        create_calibrate_app(
            synthetic_clip, frames, CAMERA, VIDEO_ID, "robby", cameras, store=r2, start=bigger
        )


@pytest.mark.parametrize(("text", "expected"), [("v3", 3), ("3", 3), ("v12", 12)])
def test_a_version_is_read_with_or_without_its_v(text, expected):
    assert calibrate.parse_version(text) == expected


@pytest.mark.parametrize("text", ["v0", "x", "v-1", "v3.json", ""])
def test_a_version_that_isn_t_one_is_refused(text):
    refusal = calibrate.parse_version(text)
    assert isinstance(refusal, calibrate.Refusal)
    assert "v<n>" in refusal.message


# ---- the setup in the catalog ----


def save_catalog(r2, rows: list[CatalogRow]) -> None:
    path = r2.root / CATALOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    CATALOG.write(CATALOG.table(rows), path)


def catalog_setups(r2) -> dict[str, str | None]:
    return {r.video_id: r.setup for r in CATALOG.rows(CATALOG.read(r2.root / CATALOG_PATH))}


CATALOG_ROWS = [
    catalog_row(VIDEO_ID, CAMERA),
    catalog_row("v_5eed00000000ca12", OTHER_CAMERA),
    catalog_row("v_5eed00000000ca13", CAMERA),
]


def test_a_save_sets_the_setup_on_the_camera_s_catalog_rows_only(client, r2):
    save_catalog(r2, CATALOG_ROWS)
    saved = client.post("/api/save", json=clicks_body())
    assert saved.status_code == 200, saved.text
    assert saved.json()["catalog_rows"] == 2
    assert catalog_setups(r2) == {
        VIDEO_ID: "dtl_high",
        "v_5eed00000000ca12": None,
        "v_5eed00000000ca13": "dtl_high",
    }


def test_an_override_is_what_gets_saved(client, cameras, r2):
    save_catalog(r2, CATALOG_ROWS)
    fit = client.post("/api/fit", json=clicks_body(setup=None)).json()
    assert fit["suggested"] == "dtl_high"

    saved = client.post("/api/save", json=clicks_body(setup="diagonal")).json()

    assert load_camera(CAMERA, saved["version"], root=cameras).setup == "diagonal"
    assert catalog_setups(r2)[VIDEO_ID] == "diagonal"


def test_a_concurrent_catalog_write_is_retried_not_lost(client, r2):
    """Someone ingests a game of this camera between the save's read and its write."""
    save_catalog(r2, CATALOG_ROWS)
    new_game = catalog_row("v_5eed00000000ca14", CAMERA)
    fired: list[str] = []

    def another_ingest(path: str) -> None:
        if path == CATALOG_PATH and not fired:
            fired.append(path)
            save_catalog(r2, [*CATALOG_ROWS, new_game])

    r2.before_write = another_ingest
    saved = client.post("/api/save", json=clicks_body()).json()

    assert fired == [CATALOG_PATH]
    assert saved["catalog_rows"] == 3
    assert catalog_setups(r2) == {
        VIDEO_ID: "dtl_high",
        "v_5eed00000000ca12": None,
        "v_5eed00000000ca13": "dtl_high",
        "v_5eed00000000ca14": "dtl_high",
    }


def test_a_failed_catalog_write_says_the_version_is_saved(client, cameras, r2, monkeypatch, caplog):
    save_catalog(r2, CATALOG_ROWS)
    cause = "catalog detail /private/var/cause.py"

    def offline(*_args, **_kwargs):
        raise RcloneError(cause)

    monkeypatch.setattr(calibrate.ingest, "set_setup", offline)
    with caplog.at_level("WARNING"):
        response = client.post("/api/save", json=clicks_body())

    assert response.status_code == 502
    body = response.json()
    assert body["version"] == 1
    assert "v1 is saved" in body["errors"][0]
    assert "catalog" in body["errors"][0]
    assert cause not in response.text
    assert cause in caplog.text
    assert load_camera(CAMERA, 1, root=cameras).setup == "dtl_high"
    assert catalog_setups(r2)[VIDEO_ID] is None


def test_with_r2_off_a_save_doesn_t_touch_the_catalog(synthetic_clip, frames, cameras):
    local = TestClient(make_app(synthetic_clip, frames, cameras, None))
    saved = local.post("/api/save", json=clicks_body()).json()
    assert (saved["version"], saved["catalog_rows"]) == (1, None)
