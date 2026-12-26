"""Pairing gold and run games and rallies, and keeping only what falls inside gold games
(docs/EVAL.md).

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

MAX_RALLY_GAP_S = 0.5
"""The rally rows pair a rally when its start and its end are both at most this far from gold's."""
MAX_SERVE_GAP_S = 3.0
"""A run serve pairs with a gold serve when they are at most this far apart. Gold serve times are
often about 0.5 s late, so the rows that judge a rally's server or winner use this gap."""
_TOLERANCE_S = 1e-9
"""Times like 125.87 and 125.37 differ by a hair over 0.5 in floating point."""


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
        (overlap_length(g, r), i, j)
        for i, g in enumerate(gold)
        for j, r in enumerate(run)
        if overlap_length(g, r) > 0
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


def match_rallies(gold: Sequence[G], run: Sequence[R]) -> list[tuple[G, R]]:
    """Pair rallies one to one when the start and the end are both within 0.5 s, by `t`.

    It makes as many pairs as possible, and among those the smallest total gap of starts and
    ends. A rally whose start matches but whose end doesn't stays unpaired. Pairs come in gold
    order.
    """
    return _match(gold, run, MAX_RALLY_GAP_S, lambda r: (r.start_t, r.end_t))


def match_starts(gold: Sequence[G], run: Sequence[R], within_s: float) -> list[tuple[G, R]]:
    """Pair rallies one to one when their starts, the serves, are within `within_s` seconds, by
    `t`, whatever their ends.

    It makes as many pairs as possible, and among those the smallest total gap. Pairs come in
    gold order.
    """
    return _match(gold, run, within_s, lambda r: (r.start_t,))


def _match(
    gold: Sequence[G],
    run: Sequence[R],
    within_s: float,
    compared: Callable[[Timed], tuple[float, ...]],
) -> list[tuple[G, R]]:
    """The most pairs whose `compared` times are each within `within_s`, then the smallest total
    gap of those times."""
    golds = sorted(gold, key=times)
    runs = sorted(run, key=times)
    # Rallies don't overlap, so some best assignment keeps both lists in time order, as two
    # crossed pairs can always be uncrossed without losing a pair or widening a gap. Dynamic
    # programming over the two sorted lists is then exact.
    # best[i][j] is (minus the pairs, total gap) of the first i gold and first j run rallies.
    best = [[(0, 0.0)] * (len(runs) + 1) for _ in range(len(golds) + 1)]
    for i, g in enumerate(golds, 1):
        for j, r in enumerate(runs, 1):
            options = [best[i - 1][j], best[i][j - 1]]
            gaps = [abs(a - b) for a, b in zip(compared(g), compared(r), strict=True)]
            if max(gaps) <= within_s + _TOLERANCE_S:
                count, total = best[i - 1][j - 1]
                for gap in gaps:  # not sum(), whose float rounding would break ties differently
                    total += gap
                options.append((count - 1, total))
            best[i][j] = min(options)
    pairs: list[tuple[G, R]] = []
    i, j = len(golds), len(runs)
    while i and j:
        if best[i][j] == best[i - 1][j]:
            i -= 1
        elif best[i][j] == best[i][j - 1]:
            j -= 1
        else:
            i, j = i - 1, j - 1
            pairs.append((golds[i], runs[j]))
    return pairs[::-1]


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


def times(item: Timed) -> tuple[float, float]:
    """An item's start and end time, as `split_by_spans` takes them."""
    return item.start_t, item.end_t


def overlaps(a: Timed, b: Timed) -> bool:
    """True when two spans share some time. Spans that only touch don't."""
    return overlap_length(a, b) > 0


def overlap_length(a: Timed, b: Timed) -> float:
    """Seconds two spans share, negative when they are apart."""
    return min(a.end_t, b.end_t) - max(a.start_t, b.start_t)
