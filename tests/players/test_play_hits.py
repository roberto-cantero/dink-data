"""From the event spotter's files to the hits the rally model reads (#340)."""

import numpy as np
import pyarrow as pa
import pytest

from dinkdata.contracts.candidates import CANDIDATES, CandidateRow
from dinkdata.players.play_hits import SURE_HIT, hits_seen
from tests.players.test_ball_serves import NEAR_SERVES, players, track
from tests.players.test_flights import CLOCK

BALL = track()
PEOPLE = players(50, NEAR_SERVES)


def every_frame(p: float = 0.1, clock=CLOCK) -> pa.Table:
    """The spotter's hit probability of each frame."""
    return pa.table({"frame": np.arange(len(clock)), "t": clock, "p_hit": np.full(len(clock), p)})


def candidate(t: float, p_hit: float, hitter: str | None = "p1", sure: float = 0.9) -> CandidateRow:
    frame = int(np.searchsorted(CLOCK, t - 1e-6))
    others = (1 - sure) / 3
    who = None
    if hitter is not None:
        a, b, c, d = (sure if p == hitter else others for p in ("p1", "p2", "p3", "p4"))
        who = (a, b, c, d)
    return CandidateRow(
        frame=frame, t=float(CLOCK[frame]), conf=p_hit, p_hit=p_hit, p_bounce=0, p_net=0, hitter=who
    )


def found(*candidates: CandidateRow, table: pa.Table = PEOPLE):
    return hits_seen(every_frame(), CANDIDATES.table(list(candidates)), BALL, table)


def test_every_frame_has_its_probability():
    got = found()
    assert np.array_equal(got.t, CLOCK)
    assert got.p == pytest.approx(0.1)
    assert len(got.hit_t) == 0 and got.hit_half == ()


def test_only_a_likely_candidate_is_a_hit():
    got = found(candidate(49.0, SURE_HIT - 0.1), candidate(50.0, SURE_HIT))
    assert got.hit_t == pytest.approx([50.0], abs=0.04)


def test_a_hit_comes_from_the_half_its_hitter_stands_in():
    got = found(candidate(49.0, 0.9, "p1"), candidate(50.0, 0.9, "p4"), candidate(51.0, 0.9, "p2"))
    assert got.hit_half == ("near", "far", "near")


def test_a_hit_whose_hitter_is_in_doubt_or_unknown_has_no_half():
    got = found(candidate(49.0, 0.9, "p1", sure=0.45), candidate(50.0, 0.9, None))
    assert got.hit_half == (None, None)


def test_a_hitter_who_is_not_seen_around_the_hit_gives_no_half():
    without = players(50, {p: at for p, at in NEAR_SERVES.items() if p != "p1"})
    assert found(candidate(50.0, 0.9, "p1"), table=without).hit_half == (None,)
    assert found(candidate(80.0, 0.9, "p1")).hit_half == (None,)


def test_a_hitter_without_a_place_on_the_floor_gives_no_half():
    ids, feet = (PEOPLE[name].to_pylist() for name in ("player_id", "foot_court"))
    feet = [None if p == "p1" else foot for p, foot in zip(ids, feet, strict=True)]
    place = PEOPLE.column_names.index("foot_court")
    nowhere = PEOPLE.set_column(place, "foot_court", pa.array(feet, pa.list_(pa.float64())))
    assert found(candidate(50.0, 0.9, "p1"), table=nowhere).hit_half == (None,)


@pytest.mark.parametrize("clock", [CLOCK[:-1], CLOCK + 0.2])
def test_hits_of_another_recording_are_refused(clock):
    with pytest.raises(ValueError, match=r"ball\.parquet"):
        hits_seen(every_frame(clock=clock), CANDIDATES.table([]), BALL, PEOPLE)
