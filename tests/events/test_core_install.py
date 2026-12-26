"""The command line, stats and eval run without scikit-learn, which is in the `cv` extra."""

import subprocess
import sys
from pathlib import Path

SCRIPT = """
import importlib.abc
import sys

BLOCKED = {"sklearn", "joblib", "threadpoolctl", "scipy", "cv2", "torch", "av"}


class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"{name} is in the cv extra")
        return None


sys.meta_path.insert(0, Block())

import dinkdata.eval.report
import dinkdata.events
import dinkdata.events.place
import dinkdata.stats.compute
from dinkdata.cli import app

try:
    app(["events", "train", "--help"])
except SystemExit as done:
    assert not done.code
print("ok")
"""


def test_the_core_install_needs_no_scikit_learn():
    root = Path(__file__).parents[2]
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT], cwd=root, capture_output=True, text=True, check=False
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("ok")
