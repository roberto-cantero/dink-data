"""Saving a trained rally model and loading it again (#340). Owner: Marti.

A model is `model.pkl` and `training.json` in `models/rallies/{version}/` of the local bucket
folder, as for the event spotter. The first is a pickle of the scikit-learn trees. Loading a pickle
can run any code it holds, and scikit-learn doesn't support one made with another version
(`events.trained`). So `load_play` reads training.json first and refuses a model that doesn't fit
before it opens the pickle. Never load a model that didn't come from our own training.
"""

import json
import pickle
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from dinkdata.events.trained import MODEL_FILE, RECORD_FILE, sklearn_version
from dinkdata.players.play_inputs import input_names
from dinkdata.players.play_model import PlayConfig, PlayModel, PlayTrees

MODELS = "models/rallies"
"""Where the bucket keeps the trained rally models, one folder for each version."""
RETRAIN = "Train a new version with dink rallies train"


class PlayModelError(ValueError):
    """A saved rally model can't be used here."""


def save_play(model: PlayModel, about: Mapping[str, Any], out: Path) -> Path:
    """Write `model` into the folder `out`, with `about` in its training.json. Returns its
    `model.pkl`."""
    trees = model.trees
    record = {
        **about,
        "config": asdict(model.config),
        "inputs": list(trees.names),
        "used": [trees.names[i] for i in trees.used],
        "scikit_learn": sklearn_version(),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / RECORD_FILE).write_text(json.dumps(record, indent=2) + "\n")
    # Last and in one step, because a version counts as finished once it has a model.
    part = out / f"{MODEL_FILE}.part"
    part.write_bytes(pickle.dumps(trees.classifier, protocol=5))
    part.replace(out / MODEL_FILE)
    return out / MODEL_FILE


def load_play(path: Path) -> PlayModel:
    """The rally model saved as the `model.pkl` at `path`."""
    record_path = path.with_name(RECORD_FILE)
    for file in (path, record_path):
        if not file.exists():
            raise PlayModelError(f"{file} is missing")
    try:
        record = json.loads(record_path.read_text())
        made, inputs = record.get("scikit_learn"), tuple(record["inputs"])
        config = PlayConfig(**{**record["config"], "windows": tuple(record["config"]["windows"])})
        names = input_names(config.windows)
        used = np.array([inputs.index(name) for name in record["used"]], dtype=int)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise PlayModelError(f"{record_path} is broken. {RETRAIN}") from error
    here = sklearn_version()
    if here is None:
        raise PlayModelError(
            "scikit-learn isn't installed. Run uv sync --extra cv --extra cpu --extra studio"
        )
    if made != here:
        raise PlayModelError(
            f"{path} was made with scikit-learn {made}, and this install has {here}. {RETRAIN}"
        )
    if inputs != names:
        raise PlayModelError(
            f"{path} was trained on other inputs than this code computes. {RETRAIN}"
        )
    with path.open("rb") as file:
        classifier = pickle.load(file)
    return PlayModel(PlayTrees(classifier, names, used), config)
