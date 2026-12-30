"""What the spotter gives the decoder: a frame that may hold an event (DESIGN 6.7)."""

from collections.abc import Sequence
from dataclasses import dataclass

import pyarrow as pa

from dinkdata.contracts.candidates import CANDIDATES, CandidateRow

MERGE_FRAMES = 2
"""Candidates this close are one event, the frames eval pairs within (docs/EVAL.md)."""
MIN_P = 0.25
"""The least probability of a clear hit, bounce or net touch. The search for the serve before a
rally's start and `dink events compare` count nothing below it. The rally decoder has its own
limits (`Weights` in `dinkdata.events.viterbi`)."""


@dataclass(frozen=True)
class Candidate:
    """One candidate, with what the decoder needs beyond the candidates.parquet row."""

    frame: int
    t: float
    p_hit: float
    p_bounce: float
    p_net: float
    hitter: tuple[float, float, float, float] | None
    xy: tuple[float, float] | None
    """The ball's pixel at the candidate, seen or from the curves. None if unknown."""

    @property
    def conf(self) -> float:
        return min(1.0, self.p_hit + self.p_bounce + self.p_net)

    def row(self) -> CandidateRow:
        return CandidateRow(
            frame=self.frame,
            t=self.t,
            conf=self.conf,
            p_hit=self.p_hit,
            p_bounce=self.p_bounce,
            p_net=self.p_net,
            hitter=self.hitter,
        )


def candidates_table(candidates: Sequence[Candidate]) -> pa.Table:
    return CANDIDATES.table([c.row() for c in candidates])


def merge(found: list[Candidate]) -> list[Candidate]:
    """One candidate per event: the strongest of any within MERGE_FRAMES of each other."""
    kept: list[Candidate] = []
    for c in sorted(found, key=lambda c: -c.conf):
        if all(abs(c.frame - k.frame) > MERGE_FRAMES for k in kept):
            kept.append(c)
    return sorted(kept, key=lambda c: c.frame)
