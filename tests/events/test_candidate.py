"""Candidates written by hand: one for each event, and their rows in candidates.parquet."""

from dinkdata.contracts.candidates import CANDIDATES
from dinkdata.events.candidate import Candidate, candidates_table, merge


def hit(frame: int, p: float) -> Candidate:
    return Candidate(frame, frame / 25, p, 0.0, 0.0, (0.7, 0.1, 0.1, 0.1), None)


def bounce(frame: int, p: float) -> Candidate:
    return Candidate(frame, frame / 25, 0.0, p, 0.0, None, (900.0, 500.0))


def test_the_strongest_candidate_within_2_frames_stays():
    weak, strong, apart = hit(10, 0.4), bounce(12, 0.8), hit(15, 0.3)

    assert merge([apart, weak, strong]) == [strong, apart]


def test_candidates_validate_as_the_contract():
    table = candidates_table([hit(10, 0.4), bounce(14, 0.8)])

    assert CANDIDATES.errors(table) == []
    rows = CANDIDATES.rows(table)
    assert [(r.frame, r.hitter is None) for r in rows] == [(10, False), (14, True)]
