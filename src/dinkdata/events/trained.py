"""The trained spotter: boosted trees that judge the frames it is given (DESIGN 6.7).

The model gives each frame the probability of a hit, a bounce, a net touch and nothing, from the
inputs in `dinkdata.events.inputs`. The frames beside an event look much like the event, so a run
of likely frames becomes one candidate, at its strongest frame.

A second set of trees looks at each player seen beside a candidate and gives the probability that
they hit the ball. Players who weren't seen then share what is left, so a hitter outside the picture
isn't taken for somebody else. The four are scaled to sum to 1 and become the candidate's `hitter`.
It is null when nobody was seen, and for a model trained without the players.

A model is `model.pkl` and `training.json` in `models/spotter/{version}/` of the local bucket
folder. The first is a pickle of the scikit-learn models. scikit-learn doesn't support loading one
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
from dinkdata.events.candidate import MERGE_FRAMES, Candidate, merge
from dinkdata.events.inputs import (
    HITTER_NAMES,
    INPUT_NAMES,
    FrameInputs,
    frame_inputs,
    hitter_names,
    input_names,
)
from dinkdata.events.view import CourtView
from dinkdata.events.wrists import Wrists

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
decoder wants 0.15 and the serve search 0.25, and a missed event can't come back later, so this
keeps weaker ones too."""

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
    groups = record.get("config", {}).get("inputs", [])
    hitter = list(hitter_names(groups))
    if (record.get("inputs"), record.get("hitter_inputs")) != (list(input_names(groups)), hitter):
        raise SpotterModelError(
            f"{model} was trained on other inputs than this code computes. {RETRAIN}"
        )


def load_spotter(model: Path) -> "TrainedSpotter":
    check_spotter(model)
    record = json.loads(model.with_name(RECORD_FILE).read_text())
    with model.open("rb") as file:
        trees = pickle.load(file)
    return TrainedSpotter(tuple(record["inputs"]), tuple(record["hitter_inputs"]), **trees)


@dataclass(frozen=True)
class TrainedSpotter:
    inputs: tuple[str, ...]
    """The names of the inputs `kinds` reads."""
    hitter_inputs: tuple[str, ...]
    """The names of the inputs `hitter` reads."""
    kinds: "HistGradientBoostingClassifier"
    """The kind of each frame."""
    hitter: "HistGradientBoostingClassifier | None"
    """Whether one player hit the ball at a frame. None when it was trained
    without the players."""

    def spot(
        self, ball: pa.Table, view: CourtView, wrists: Wrists | None, spans: Sequence[Span]
    ) -> list[Candidate]:
        """The candidates among the frames of `spans`, in frame order."""
        return self.judge(ball, frame_inputs(ball, view, wrists), spans)

    def judge(self, ball: pa.Table, inputs: FrameInputs, spans: Sequence[Span]) -> list[Candidate]:
        """`spot`, from the inputs of `ball`."""
        frames, times = column(ball, "frame"), column(ball, "t")
        found: list[Candidate] = []
        for first, last in spans:
            rows = np.flatnonzero((frames >= first) & (frames <= last))
            if not len(rows):
                continue
            p = self._kinds(inputs.values[rows])
            peaks = sorted({int(k) for kind in range(1, len(KINDS)) for k in _peaks(p[:, kind])})
            hitters = self._hitters(inputs.hitter[rows[peaks]])
            for k, hitter in zip(peaks, hitters, strict=True):
                row, xy = rows[k], inputs.xy[rows[k]]
                p_hit = float(p[k, KINDS.index("hit")])
                found.append(
                    Candidate(
                        frame=int(frames[row]),
                        t=float(times[row]),
                        p_hit=p_hit,
                        p_bounce=float(p[k, KINDS.index("bounce")]),
                        p_net=float(p[k, KINDS.index("net")]),
                        hitter=hitter if p_hit > 0 else None,
                        xy=(float(xy[0]), float(xy[1])) if np.isfinite(xy).all() else None,
                    )
                )
        return merge(found)

    def hit_probabilities(self, ball: pa.Table, view: CourtView, wrists: Wrists | None) -> pa.Table:
        """The probability of a hit at every frame of a recording: `frame`, `t` and `p_hit`, one
        row for each row of `ball`. It needs no rallies."""
        return self.hit_probabilities_from(ball, frame_inputs(ball, view, wrists))

    def hit_probabilities_from(self, ball: pa.Table, inputs: FrameInputs) -> pa.Table:
        """`hit_probabilities`, from the inputs of `ball`."""
        p_hit = self._kinds(inputs.values)[:, KINDS.index("hit")]
        return (
            ball.select(["frame", "t"])
            .replace_schema_metadata()
            .append_column(pa.field("p_hit", pa.float64(), nullable=False), pa.array(p_hit))
        )

    def _kinds(self, values: np.ndarray) -> np.ndarray:
        """The probability of each of KINDS for rows of `FrameInputs.values`. 0 for a kind the
        training had no example of."""
        p = np.zeros((len(values), len(KINDS)))
        if len(values):
            used = [INPUT_NAMES.index(name) for name in self.inputs]
            p[:, np.asarray(self.kinds.classes_, dtype=int)] = self.kinds.predict_proba(
                values[:, used]
            )
        return p

    def _hitters(self, players: np.ndarray) -> list[tuple[float, float, float, float] | None]:
        """The probability of each player at each of (N, 4, len(HITTER_NAMES)) inputs."""
        count = len(players)
        if self.hitter is None or not count:
            return [None] * count
        seen = seen_players(players)
        p = np.zeros(seen.shape)
        if seen.any():
            used = [HITTER_NAMES.index(name) for name in self.hitter_inputs]
            p[seen] = self.hitter.predict_proba(players[seen][:, used])[:, 1]
        left = np.clip(1 - p.sum(axis=1), 0, None)
        unseen = (~seen).sum(axis=1)
        p = np.where(seen, p, (left / np.maximum(unseen, 1))[:, None])
        total = p.sum(axis=1, keepdims=True)
        known = seen.any(axis=1) & (total[:, 0] > 0)
        p /= np.where(total > 0, total, 1)
        return [
            (a, b, c, d) if somebody else None
            for (a, b, c, d), somebody in zip(p.tolist(), known.tolist(), strict=True)
        ]


def seen_players(players: np.ndarray) -> np.ndarray:
    """Which players of (N, 4, len(HITTER_NAMES)) inputs have a wrist and a ball to compare."""
    return np.asarray(np.isfinite(players[:, :, HITTER_NAMES.index("wrist_ft")]))


def _peaks(p: np.ndarray) -> list[int]:
    """The places where `p` is at least LEAST_P and no neighbour within MERGE_FRAMES is higher.
    Trees often give neighbours the same value, so equal places in a row count once, in the
    middle."""
    padded = np.pad(p, MERGE_FRAMES)
    highest = np.lib.stride_tricks.sliding_window_view(padded, 2 * MERGE_FRAMES + 1).max(axis=1)
    top = np.flatnonzero((p >= LEAST_P) & (p == highest))
    runs = np.split(top, np.flatnonzero(np.diff(top) > 1) + 1)
    return [int(run[len(run) // 2]) for run in runs if len(run)]
