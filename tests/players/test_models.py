"""Device choice and the model wrappers. The wrappers load pretrained weights, so the tests that
download them are marked `data`."""

import numpy as np
import pytest

from dinkdata.players import models


def test_cuda_wins_over_mps(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert models.pick_device() == "cuda"


def test_mps_without_cuda(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert models.pick_device() == "mps"


def test_cpu_without_either(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert models.pick_device() == "cpu"


def test_the_cache_folder_can_be_moved(monkeypatch, tmp_path):
    monkeypatch.setenv("DINKDATA_MODELS", str(tmp_path / "m"))
    assert models.cache_dir() == tmp_path / "m"


def test_regions_are_cropped_inside_the_frame():
    assert models.clip_region((-10, 5, 300, 900), width=200, height=100) == (0, 5, 200, 100)


def test_boxes_from_a_crop_move_back_to_the_frame():
    boxes = np.array([[1.0, 2.0, 3.0, 4.0]])
    assert models.shift_boxes(boxes, (10, 20, 50, 60)).tolist() == [[11, 22, 13, 24]]


def v2(root, text):
    (root / "cpu.max").write_text(text)


def v1(root, quota, period="100000\n"):
    (root / "cpu").mkdir()
    (root / "cpu" / "cpu.cfs_quota_us").write_text(quota)
    (root / "cpu" / "cpu.cfs_period_us").write_text(period)


@pytest.mark.parametrize(
    ("text", "cores"),
    [
        ("800000 100000\n", 8),
        ("680000 100000\n", 7),  # the 6.8-core pod of #277, which was fast with 7 threads
        ("50000 100000\n", 1),
        ("max 100000\n", None),
        ("", None),
        ("lots 100000\n", None),
        ("800000 0\n", None),
    ],
)
def test_the_cpu_limit_of_a_cgroup_v2_container(tmp_path, text, cores):
    v2(tmp_path, text)
    assert models.cpu_limit(tmp_path) == cores


@pytest.mark.parametrize(
    ("quota", "cores"), [("800000\n", 8), ("680000\n", 7), ("50000\n", 1), ("-1\n", None)]
)
def test_the_cpu_limit_of_a_cgroup_v1_container(tmp_path, quota, cores):
    v1(tmp_path, quota)
    assert models.cpu_limit(tmp_path) == cores


def test_no_cpu_limit_without_readable_cgroup_files(tmp_path):
    assert models.cpu_limit(tmp_path / "missing") is None
    (tmp_path / "cpu.max").mkdir()  # reading it raises an OSError, as a file without access does
    assert models.cpu_limit(tmp_path) is None


@pytest.mark.parametrize(("limit", "threads"), [(7, 7), (None, 0)])
def test_the_pose_model_gets_a_thread_for_each_core_of_the_limit(monkeypatch, limit, threads):
    """0 is onnxruntime's default, its own choice, for a machine without a limit."""
    onnxruntime = pytest.importorskip("onnxruntime")
    seen = {}
    monkeypatch.setattr(
        onnxruntime, "InferenceSession", lambda path, **kwargs: seen.update(kwargs) or "session"
    )
    monkeypatch.setattr(models, "_download_rtmpose", lambda folder: folder / "pose.onnx")
    monkeypatch.setattr(models, "cpu_limit", lambda: limit)
    assert models.RTMPose()._load() == "session"
    assert seen["sess_options"].intra_op_num_threads == threads
    assert "CPUExecutionProvider" in seen["providers"]


@pytest.mark.data
def test_the_detector_finds_nobody_on_an_empty_court(synthetic_clip):
    """A court with no people gives no person boxes."""
    from dinkdata.video.reader import VideoReader

    with VideoReader(synthetic_clip) as video:
        image = video[0].image
    detections = models.PersonDetector(size="nano")(image)
    assert detections.boxes.shape == (0, 4)


@pytest.mark.data
def test_pose_runs_on_a_box():
    image = np.full((256, 192, 3), 120, dtype=np.uint8)
    keypoints = models.RTMPose()(image, np.array([[20.0, 20.0, 170.0, 240.0]]))
    assert keypoints.shape == (1, 17, 3)
    assert ((keypoints[..., 2] >= 0) & (keypoints[..., 2] <= 1)).all()


@pytest.mark.data
def test_the_thread_count_does_not_change_the_keypoints(monkeypatch):
    """Against onnxruntime's default, on made-up pictures with 1 to 12 boxes. The positions are
    exactly equal. With 1 or 2 threads the scores of a picture with one box moved by up to 1e-6
    on a Mac, and 1e-5 is the most we accept (#300)."""
    rng = np.random.default_rng(300)
    scenes = []
    for people in (1, 4, 6, 12):
        coarse = rng.integers(0, 256, (18, 32, 3), dtype=np.uint8)
        noise = rng.integers(0, 40, (720, 1280, 3), dtype=np.uint8)
        image = coarse.repeat(40, axis=0).repeat(40, axis=1) // 2 + noise
        corner = rng.uniform((0, 0), (1100, 450), (people, 2))
        size = rng.uniform((40, 90), (180, 270), (people, 2))
        scenes.append((image, np.hstack([corner, corner + size])))

    def keypoints(limit):
        monkeypatch.setattr(models, "cpu_limit", lambda: limit)
        model = models.RTMPose()
        found = [model(image, boxes) for image, boxes in scenes]
        assert model._session.get_session_options().intra_op_num_threads == (limit or 0)
        return found

    default = keypoints(None)
    for threads in (1, 2, 3, 7, 16):
        for expected, found in zip(default, keypoints(threads), strict=True):
            np.testing.assert_array_equal(found[..., :2], expected[..., :2])
            np.testing.assert_allclose(found[..., 2], expected[..., 2], rtol=0, atol=1e-5)


def test_the_embedder_runs_on_the_installed_transformers(monkeypatch):
    """The test on real weights is marked `data`, so CI skips it. This one swaps in a tiny random
    DINOv2, and fails when the `cv` extra is installed without a working `transformers`."""
    pytest.importorskip("torch")
    from transformers import Dinov2Config, Dinov2Model

    model = Dinov2Model(
        Dinov2Config(hidden_size=384, num_hidden_layers=1, num_attention_heads=6, patch_size=14)
    )
    monkeypatch.setattr(Dinov2Model, "from_pretrained", lambda *args, **kwargs: model)
    image = np.full((256, 192, 3), 120, dtype=np.uint8)
    embedding = models.DinoEmbedder(device="cpu")(image, np.array([[20.0, 20.0, 170.0, 240.0]]))
    assert embedding.shape == (1, 384)
    assert np.linalg.norm(embedding[0]) == pytest.approx(1, abs=1e-4)


@pytest.mark.data
def test_dino_embeddings_are_unit_length():
    image = np.full((256, 192, 3), 120, dtype=np.uint8)
    embedding = models.DinoEmbedder()(image, np.array([[20.0, 20.0, 170.0, 240.0]]))
    assert embedding.shape == (1, 384)
    assert np.linalg.norm(embedding[0]) == pytest.approx(1, abs=1e-4)
