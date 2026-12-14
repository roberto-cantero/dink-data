"""Which device this machine has, and what it is called in run.json."""

import platform
import subprocess
from pathlib import Path

from dinkdata.contracts.run import DeviceType


def pick_device() -> DeviceType:
    """cuda, mps or cpu, as the player models pick it. cpu when PyTorch isn't installed."""
    from dinkdata.players import models

    try:
        device = models.pick_device()
    except ImportError:
        return "cpu"
    return "cuda" if device == "cuda" else "mps" if device == "mps" else "cpu"


def device_name(device: DeviceType) -> str:
    """The GPU's name on cuda, or else the chip's, such as Apple M3. Never the host name."""
    if device == "cuda":
        import torch

        return torch.cuda.get_device_name()[:100]
    return (_chip() or platform.machine() or "unknown")[:100]


def _chip() -> str:
    """The processor's name on macOS and Linux, or an empty string."""
    try:
        if platform.system() == "Darwin":
            command = ["sysctl", "-n", "machdep.cpu.brand_string"]
            return subprocess.run(
                command, capture_output=True, text=True, check=False
            ).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return ""
