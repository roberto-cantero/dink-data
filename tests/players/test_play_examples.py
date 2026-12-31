"""Which moments of a silver game teach the rally model, and what (#340)."""

import numpy as np
import pytest

from dinkdata.contracts.game_log import Rally
from dinkdata.contracts.games import Serve
from dinkdata.players.play_examples import EDGE_S, LONG_GAP_S, NO_RALLY, RALLY, UNKNOWN, Stretch

T = np.arange(0, 400, 0.1)


def rally(start_t: float, end_t: float, *, reviewed: bool = True) -> Rally:
    return Rally(
        id=f"g1_r{int(start_t)}",
        start_t=start_t,
        end_t=end_t,
        start_frame=int(start_t * 30),
        end_frame=int(end_t * 30),
        serve=Serve(server="p1", side="right", receiver=None, conf=1.0),
        winner_team=None,
        winner_source=None,
        replay=False,
        end_reason=None,
        reviewed=reviewed,
        conf=1.0,
        events=[],
    )


THREE = [rally(50, 60), rally(80, 85), rally(110, 120)]


def kind(stretch: Stretch, t: float) -> int:
    return int(stretch.examples(T)[int(round(t * 10))])


def test_a_labelled_rally_is_play_and_the_gap_to_the_next_one_is_not():
    stretch = Stretch.of([THREE])
    assert kind(stretch, 55) == RALLY
    assert kind(stretch, 70) == NO_RALLY
    assert kind(stretch, 82) == RALLY


def test_nothing_is_known_outside_the_labelled_rallies():
    stretch = Stretch.of([THREE])
    assert kind(stretch, 40) == UNKNOWN
    assert kind(stretch, 130) == UNKNOWN


@pytest.mark.parametrize(
    ("edge", "before", "after"),
    [(50, UNKNOWN, RALLY), (60, RALLY, NO_RALLY), (80, NO_RALLY, RALLY), (85, RALLY, NO_RALLY)],
)
def test_the_moments_around_a_start_and_an_end_teach_nothing(edge, before, after):
    stretch = Stretch.of([THREE])
    assert kind(stretch, edge - EDGE_S - 0.1) == before
    assert kind(stretch, edge - EDGE_S + 0.1) == UNKNOWN
    assert kind(stretch, edge + EDGE_S - 0.1) == UNKNOWN
    assert kind(stretch, edge + EDGE_S + 0.1) == after


@pytest.mark.parametrize("clip", [(65.0, 67.0), (59.0, 61.0), (79.9, 82.0), (40.0, 140.0)])
def test_a_gap_that_a_clip_touches_is_unknown_because_it_may_hold_a_skipped_rally(clip):
    stretch = Stretch.of([THREE], clips=[clip])
    assert kind(stretch, 70) == UNKNOWN
    assert kind(stretch, 55) == RALLY


def test_a_clip_elsewhere_changes_no_other_gap():
    stretch = Stretch.of([THREE], clips=[(65.0, 67.0), (200.0, 202.0)])
    assert kind(stretch, 95) == NO_RALLY


def test_a_break_in_play_is_unknown():
    late = rally(120 + LONG_GAP_S, 130 + LONG_GAP_S)
    stretch = Stretch.of([[*THREE, late]])
    assert kind(stretch, 180) == UNKNOWN
    assert kind(stretch, 125 + LONG_GAP_S) == RALLY


def test_the_gap_between_two_games_is_unknown():
    stretch = Stretch.of([THREE[:2], THREE[2:]])
    assert kind(stretch, 70) == NO_RALLY
    assert kind(stretch, 95) == UNKNOWN


def test_a_rally_nobody_reviewed_and_the_gaps_beside_it_are_unknown():
    stretch = Stretch.of([[rally(50, 60), rally(80, 85, reviewed=False), rally(110, 120)]])
    assert [kind(stretch, t) for t in (55, 70, 82, 95, 115)] == [
        RALLY, UNKNOWN, UNKNOWN, UNKNOWN, RALLY,
    ]  # fmt: skip


def test_rallies_out_of_order_give_the_same_examples():
    assert np.array_equal(Stretch.of([THREE[::-1]]).examples(T), Stretch.of([THREE]).examples(T))


def test_a_run_rally_is_judged_only_where_the_labels_know():
    stretch = Stretch.of([THREE], clips=[(65.0, 67.0)])
    judged = {t: stretch.judges(t) for t in (40, 52, 70, 95, 118, 130)}
    assert judged == {40: False, 52: True, 70: False, 95: True, 118: True, 130: False}
