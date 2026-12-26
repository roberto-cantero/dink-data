"""The trained spotter: boosted trees that judge every frame of a rally (DESIGN 6.7).

The model gives each frame the probability of a hit, a bounce, a net touch and nothing, from the
inputs in `dinkdata.events.inputs`. The frames beside an event look much like the event, so a run
of likely frames becomes one candidate, at its strongest frame. It names no hitters yet, so every
candidate's `hitter` is null.

A model is `model.pkl` and `training.json` in `models/spotter/{version}/` of the local bucket
folder. The first is a pickle of a scikit-learn model. scikit-learn doesn't support loading one
with another version than it was made with, and loading a pickle can run any code it holds
(https://scikit-learn.org/stable/model_persistence.html). So `load_spotter` reads training.json
first and refuses another version before it opens the pickle, and `dink run` only opens models in
that local folder. Never load a model that didn't come from our own training.
"""

import json
import pickle
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from dinkdata.contracts.tables import column
from dinkdata.events.inputs import INPUT_NAMES, frame_inputs
from dinkdata.events.spot import MERGE_FRAMES, Candidate, merge
from dinkdata.events.view import CourtView

if TYPE_CHECKING:
    from sklearn.ensemble import HistGradientBoostingClassifier

MODELS = "models/spotter"
"""Where the bucket keeps the trained spotters, one folder for each version."""
MODEL_FILE = "model.pkl"
RECORD_FILE = "training.json"
VERSION = r"v[1-9][0-9]*"
"""The name of a trained spotter's version, such as v1."""
KINDS = ("nothing", "hit", "bounce", "net")
"""What a frame can hold. The model's classes are positions in this list."""
LEAST_P = 0.05
"""A frame is a candidate when a hit, a bounce or a net touch is at least this likely. The
decoder wants 0.25, and a missed event can't come back later, so this keeps weaker ones too."""

RETRAIN = "Train a new version with dink events train"

Span = tuple[int, int]
"""The first and last frame of a stretch to judge."""


class SpotterModelError(ValueError):
    """A trained spotter's model can't be used here."""


class MissingSpotterError(SpotterModelError):
    """One of the model's two files isn't there."""


def sklearn_version() -> str | None:
    """The installed scikit-learn, or None without the `cv` extra."""
    try:
        return version("scikit-learn")
    except PackageNotFoundError:
        return None


def check_spotter(model: Path) -> None:
    """Raise `SpotterModelError` unless `model` can be loaded here. Doesn't open the pickle."""
    record_path = model.with_name(RECORD_FILE)
    for path in (model, record_path):
        if not path.exists():
            raise MissingSpotterError(f"{path} is missing")
    record = json.loads(record_path.read_text())
    made, here = record.get("scikit_learn"), sklearn_version()
    if here is None:
        raise SpotterModelError(
            "scikit-learn isn't installed. Run uv sync --extra cv --extra cpu --extra studio"
        )
    if made != here:
        raise SpotterModelError(
            f"{model} was made with scikit-learn {made}, and this install has {here}. {RETRAIN}"
        )
    if record.get("inputs") != list(INPUT_NAMES):
        raise SpotterModelError(
            f"{model} was trained on other inputs than this code computes. {RETRAIN}"
        )


def load_spotter(model: Path) -> "TrainedSpotter":
    check_spotter(model)
    with model.open("rb") as file:
        return TrainedSpotter(pickle.load(file))


@dataclass(frozen=True)
class TrainedSpotter:
    trees: "HistGradientBoostingClassifier"

    def spot(self, ball: pa.Table, view: CourtView, spans: Sequence[Span]) -> list[Candidate]:
        """The candidates among the frames of `spans`, in frame order."""
        frames, times = column(ball, "frame"), column(ball, "t")
        inputs = frame_inputs(ball, view)
        found: list[Candidate] = []
        for first, last in spans:
            rows = np.flatnonzero((frames >= first) & (frames <= last))
            if not len(rows):
                continue
            p = np.zeros((len(rows), len(KINDS)))
            p[:, np.asarray(self.trees.classes_, dtype=int)] = self.trees.predict_proba(
                inputs.values[rows]
            )
            peaks = {int(k) for kind in range(1, len(KINDS)) for k in _peaks(p[:, kind])}
            for k in sorted(peaks):
                row, xy = rows[k], inputs.xy[rows[k]]
                found.append(
                    Candidate(
                        frame=int(frames[row]),
                        t=float(times[row]),
                        p_hit=float(p[k, KINDS.index("hit")]),
                        p_bounce=float(p[k, KINDS.index("bounce")]),
                        p_net=float(p[k, KINDS.index("net")]),
                        hitter=None,
                        xy=(float(xy[0]), float(xy[1])) if np.isfinite(xy).all() else None,
                    )
                )
        return merge(found)


def _peaks(p: np.ndarray) -> list[int]:
    """The places where `p` is at least LEAST_P and no neighbour within MERGE_FRAMES is higher.
    Trees often give neighbours the same value, so equal places in a row count once, in the
    middle."""
    padded = np.pad(p, MERGE_FRAMES)
    highest = np.lib.stride_tricks.sliding_window_view(padded, 2 * MERGE_FRAMES + 1).max(axis=1)
    top = np.flatnonzero((p >= LEAST_P) & (p == highest))
    runs = np.split(top, np.flatnonzero(np.diff(top) > 1) + 1)
    return [int(run[len(run) // 2]) for run in runs if len(run)]
