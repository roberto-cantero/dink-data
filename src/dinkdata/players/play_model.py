"""The rally model: boosted trees that judge every moment of a recording (#340). Owner: Marti.

The trees give each moment of `play_inputs` the probability that a rally is on, and `play_rallies`
turns those into serves. scikit-learn is in the `cv` extra, so it is imported only to train.
"""

from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING

import numpy as np

from dinkdata.players.play_inputs import PlayInputs
from dinkdata.players.play_rallies import Span, stretches

if TYPE_CHECKING:
    from sklearn.ensemble import HistGradientBoostingClassifier


@dataclass(frozen=True)
class PlayConfig:
    """The settings of a rally model. The first five are the ones tried on silver (`SETTINGS`), and
    the others are fixed."""

    windows: tuple[float, ...] = (1.0, 3.0)
    """How far the inputs look to each side of a moment, in seconds."""
    rounds: int = 100
    leaves: int = 7
    """The most leaves of a tree."""
    at_least: float = 0.4
    """The probability from which a moment counts as play."""
    join_s: float = 1.0
    """Two stretches of play with less than this between them are one."""
    learning_rate: float = 0.05
    leaf_moments: int = 50
    """The fewest moments in a leaf."""
    l2: float = 1.0
    seed: int = 0

    @property
    def trees(self) -> tuple[tuple[float, ...], int, int]:
        """What the trees depend on. Settings that share it differ only in how they are read."""
        return self.windows, self.rounds, self.leaves


SETTINGS: tuple[PlayConfig, ...] = tuple(
    PlayConfig(windows, rounds, leaves, at_least, join_s)
    for (rounds, leaves), windows, at_least, join_s in product(
        ((100, 7), (300, 15)), ((1.0, 3.0), (1.0, 3.0, 8.0)), (0.4, 0.5, 0.6, 0.7), (1.0, 2.0)
    )
)
"""Every setting tried, the simplest first."""
CHOSEN = PlayConfig(windows=(1.0, 3.0, 8.0), rounds=300, leaves=15, at_least=0.7, join_s=2.0)
"""The settings picked on the 10 silver games, each camera left out in turn. They were posted on
#340 before dev was scored."""


@dataclass(frozen=True)
class PlayTrees:
    classifier: "HistGradientBoostingClassifier"
    names: tuple[str, ...]
    """Every input's name, in order."""
    used: np.ndarray
    """The places of the inputs the trees learned from."""

    def judge(self, inputs: PlayInputs) -> np.ndarray:
        """The probability of play at each moment."""
        if inputs.names != self.names:
            raise ValueError("these inputs aren't the ones the rally model learned from")
        return self.classifier.predict_proba(inputs.values[:, self.used])[:, 1]


@dataclass(frozen=True)
class PlayModel:
    trees: PlayTrees
    config: PlayConfig

    def play(self, inputs: PlayInputs) -> list[Span]:
        """The stretches of a recording in which a rally is on."""
        limits = self.config
        p = self.trees.judge(inputs)
        return stretches(inputs.t, p, at_least=limits.at_least, join_s=limits.join_s)


def fit_trees(
    x: np.ndarray, y: np.ndarray, names: tuple[str, ...], config: PlayConfig
) -> PlayTrees:
    """Train on moments that are play (1) or not (0). The same moments and settings give the same
    trees.

    An input that is missing at every moment, as the hits are without a spotter, is left out,
    because scikit-learn can't bin it."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    classifier = HistGradientBoostingClassifier(
        max_iter=config.rounds,
        learning_rate=config.learning_rate,
        max_leaf_nodes=config.leaves,
        min_samples_leaf=config.leaf_moments,
        l2_regularization=config.l2,
        early_stopping=False,  # pyright: ignore[reportArgumentType]
        random_state=config.seed,
    )
    used = np.flatnonzero(np.isfinite(x).any(axis=0))
    with threadpool_limits(1):
        classifier.fit(x[:, used], y)
    return PlayTrees(classifier, names, used)
