"""What silver labels teach the rally model (#340). Owner: Marti.

A silver game holds about 14 labelled rallies in a row. A moment inside one of them teaches "rally"
and a moment in the gap between two of them teaches "no rally".

Silver skips a rally that holds a hand-clicked ball clip, so the gap around such a clip can hold a
real rally. A gap that a clip touches is therefore unknown, never "no rally". So are:

- a gap of `LONG_GAP_S` or longer, where the players may warm up or start another game
- the gap between two labelled games
- a rally nobody has reviewed, and the gaps on both sides of it
- the moments within `EDGE_S` of a labelled start or end
- everything before the first labelled rally and after the last one

Counting follows the same rule. A run's rally that starts where the labels don't know (`judges`) is
neither right nor false.

Gold never trains (docs/EVAL.md). Whoever reads the labels checks that the game is a train game.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from dinkdata.contracts.game_log import Rally

RALLY, NO_RALLY, UNKNOWN = 1, 0, -1

LONG_GAP_S = 120.0
"""As long as the gap that splits two runs of serves (`game_mode.RUN_GAP_S`), so the model never
works across one either."""
EDGE_S = 0.5
"""A rally's end is the deciding moment, and the ball and the players move on after it."""

Span = tuple[float, float]


def _touch(a: Span, b: Span) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


@dataclass(frozen=True)
class Stretch:
    """The labelled part of a silver game."""

    rallies: tuple[Rally, ...]
    """The reviewed rallies, in time order."""
    quiet: tuple[Span, ...]
    """The gaps between two rallies that are known to hold none."""

    @classmethod
    def of(cls, games: Iterable[Sequence[Rally]], clips: Sequence[Span] = ()) -> "Stretch":
        """From each labelled game's rallies and the hand-clicked clips of the video, in seconds."""
        reviewed: list[Rally] = []
        quiet: list[Span] = []
        for game in games:
            rallies = sorted(game, key=lambda r: r.start_t)
            reviewed += [r for r in rallies if r.reviewed]
            for before, after in zip(rallies, rallies[1:], strict=False):
                gap = (before.end_t, after.start_t)
                known = before.reviewed and after.reviewed and gap[1] - gap[0] < LONG_GAP_S
                if known and not any(_touch(gap, clip) for clip in clips):
                    quiet.append(gap)
        return cls(tuple(sorted(reviewed, key=lambda r: r.start_t)), tuple(sorted(quiet)))

    def examples(self, t: np.ndarray) -> np.ndarray:
        """`RALLY`, `NO_RALLY` or `UNKNOWN` for each of the times."""
        kinds = np.full(len(t), UNKNOWN)
        spans = [(NO_RALLY, gap) for gap in self.quiet]
        spans += [(RALLY, (r.start_t, r.end_t)) for r in self.rallies]
        for kind, (start, end) in spans:
            kinds[(t > start + EDGE_S) & (t < end - EDGE_S)] = kind
        return kinds

    def judges(self, t: float) -> bool:
        """Whether the labels say if a rally that starts at `t` is real."""
        spans = [*self.quiet, *((r.start_t, r.end_t) for r in self.rallies)]
        return any(start <= t <= end for start, end in spans)
