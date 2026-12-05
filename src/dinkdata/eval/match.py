"""Pairing gold and run games, and keeping only what falls inside gold games (docs/EVAL.md).

Times are `t` seconds, never frames divided by a frame rate.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar


class Timed(Protocol):
    @property
    def start_t(self) -> float: ...

    @property
    def end_t(self) -> float: ...


G = TypeVar("G", bound=Timed)
R = TypeVar("R", bound=Timed)
T = TypeVar("T")


@dataclass(frozen=True)
class TimeSpan:
    """The time a gold game covers, in seconds."""

    start_t: float
    end_t: float


def match_games(gold: Sequence[G], run: Sequence[R]) -> list[tuple[G, R]]:
    """Pair games one to one by the largest time overlap, largest first.

    Games that only touch or don't overlap stay unpaired. Pairs come in gold order.
    """
    overlaps = [
        (_overlap(g, r), i, j)
        for i, g in enumerate(gold)
        for j, r in enumerate(run)
        if _overlap(g, r) > 0
    ]
    overlaps.sort(key=lambda o: (-o[0], o[1], o[2]))
    used_gold: set[int] = set()
    used_run: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _, i, j in overlaps:
        if i not in used_gold and j not in used_run:
            used_gold.add(i)
            used_run.add(j)
            pairs.append((i, j))
    return [(gold[i], run[j]) for i, j in sorted(pairs)]


def split_by_spans(
    items: Sequence[T], spans: Sequence[TimeSpan], when: Callable[[T], tuple[float, float]]
) -> tuple[list[T], list[T]]:
    """Items inside a gold game, and items outside every gold game.

    `when` gives an item's start and end time. An event is a point, so its start and end are
    its `t`. An item is inside when its middle lies in a span, edges included, so a run rally
    that starts a moment before the labelled game start still counts.
    """
    inside: list[T] = []
    outside: list[T] = []
    for item in items:
        start, end = when(item)
        middle = (start + end) / 2
        if any(s.start_t <= middle <= s.end_t for s in spans):
            inside.append(item)
        else:
            outside.append(item)
    return inside, outside


def _overlap(a: Timed, b: Timed) -> float:
    return min(a.end_t, b.end_t) - max(a.start_t, b.start_t)
