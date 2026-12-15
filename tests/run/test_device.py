"""The machine's device and the name run.json gives it."""

import platform

from dinkdata.players import models
from dinkdata.run.device import device_name, pick_device


def test_without_pytorch_the_device_is_the_cpu(monkeypatch):
    def missing() -> str:
        raise ImportError("no torch")

    monkeypatch.setattr(models, "pick_device", missing)
    assert pick_device() == "cpu"


def test_the_device_is_the_one_the_player_models_use(monkeypatch):
    for device in ("cuda", "mps", "cpu"):
        monkeypatch.setattr(models, "pick_device", lambda d=device: d)
        assert pick_device() == device


def test_the_name_is_the_chips_and_never_the_host_name():
    name = device_name("cpu")
    assert 1 <= len(name) <= 100
    assert name == device_name("mps")
    assert platform.node() not in name
