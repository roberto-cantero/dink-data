"""Finding serves from where people stand: the rule-based serve detector (DESIGN 6.6 steps 7, 9)."""

import pytest

from dinkdata.court.zones import Point
from dinkdata.players.formation import DEEP_FT, KITCHEN_FT, People, find_serves, stance

# Near team serves from the right: the near server stands right of centre, which is larger x for
# the near team. The far receiver on the far team's right is at smaller x, back at its baseline,
# and the receiver's partner waits at the far kitchen line (y 15).
NEAR_SERVES_RIGHT: list[Point] = [(15.0, 43.0), (5.0, 43.0), (5.0, 1.0), (15.0, 14.0)]
# The far team serves from its left (larger x for the far team) to the near receiver on the near
# team's left (smaller x), whose partner waits at the near kitchen line (y 29).
FAR_SERVES_LEFT: list[Point] = [(15.0, 1.0), (5.0, 1.0), (5.0, 43.0), (15.0, 30.0)]
RALLY: list[Point] = [(6.0, 29.0), (14.0, 30.0), (5.0, 15.0), (15.0, 16.0)]
"""Mid-rally: everyone at the kitchen lines, so no serve formation."""


def test_a_near_serve_from_the_right_names_server_partner_receiver_and_partner():
    found = stance(NEAR_SERVES_RIGHT)
    assert found is not None
    assert (found.half, found.side) == ("near", "right")
    assert (found.server, found.partner, found.receiver, found.receiver_partner) == (0, 1, 2, 3)


def test_a_far_serve_from_the_left():
    found = stance(FAR_SERVES_LEFT)
    assert found is not None
    assert (found.half, found.side) == ("far", "left")
    assert (found.server, found.partner, found.receiver, found.receiver_partner) == (0, 1, 2, 3)


def test_the_kitchen_cut_stays_below_the_deep_cut():
    """A receiver must never count as both back and in front: a retune must keep the order."""
    assert KITCHEN_FT < DEEP_FT


def test_everyone_at_the_kitchen_is_no_formation():
    assert stance(RALLY) is None


def test_three_people_on_court_is_no_formation():
    assert stance(NEAR_SERVES_RIGHT[:3]) is None


def test_a_spectator_far_behind_the_baseline_doesnt_break_the_formation():
    found = stance([*NEAR_SERVES_RIGHT, (10.0, 58.0)])
    assert found is not None
    assert found.server == 0


def frames(spans: list[tuple[float, float, list[Point]]], step: float = 0.1) -> list[People]:
    """Sampled frames every `step` seconds; each span shows the same feet from start to end."""
    out: list[People] = []
    for start, end, feet in spans:
        t = start
        while t < end - 1e-9:
            out.append(People(frame=len(out) * 3, t=round(t, 3), feet=feet))
            t += step
    return out


def test_one_formation_run_then_the_rally_is_one_serve_at_the_run_end_minus_the_lead():
    timeline = frames([(0.0, 4.0, NEAR_SERVES_RIGHT), (4.0, 10.0, RALLY)])
    serves = find_serves(timeline, lead=1.0)
    assert len(serves) == 1
    serve = serves[0]
    assert (serve.half, serve.side) == ("near", "right")
    assert serve.formation_start_t == 0.0
    assert serve.t == pytest.approx(2.9)
    assert serve.frame == next(p.frame for p in timeline if p.t == pytest.approx(2.9))
    assert serve.conf == pytest.approx(1.0)


def test_a_formation_shorter_than_the_minimum_is_not_a_serve():
    timeline = frames([(0.0, 0.5, NEAR_SERVES_RIGHT), (0.5, 5.0, RALLY)])
    assert find_serves(timeline, lead=1.0) == []


def test_a_short_dropout_inside_the_formation_keeps_one_serve_with_lower_confidence():
    timeline = frames(
        [(0.0, 2.0, NEAR_SERVES_RIGHT), (2.0, 2.3, RALLY), (2.3, 4.0, NEAR_SERVES_RIGHT)]
        + [(4.0, 8.0, RALLY)]
    )
    serves = find_serves(timeline, lead=1.0)
    assert len(serves) == 1
    assert serves[0].conf == pytest.approx(37 / 40)


def test_two_formations_with_a_rally_between_are_two_serves_in_order():
    timeline = frames(
        [(0.0, 3.0, NEAR_SERVES_RIGHT), (3.0, 15.0, RALLY), (15.0, 18.0, FAR_SERVES_LEFT)]
        + [(18.0, 25.0, RALLY)]
    )
    serves = find_serves(timeline, lead=1.0)
    assert [(s.half, s.side) for s in serves] == [("near", "right"), ("far", "left")]
    assert serves[1].formation_start_t == 15.0


def test_a_change_of_side_starts_a_new_run():
    """The server's partner can't swap sides with them in under a second, so a new side is a
    new serve formation, such as the same team serving again after a point."""
    near_left = [(5.0, 43.0), (15.0, 43.0), (15.0, 1.0), (5.0, 14.0)]
    timeline = frames(
        [(0.0, 3.0, NEAR_SERVES_RIGHT), (3.0, 3.6, RALLY), (3.6, 7.0, near_left)]
        + [(7.0, 9.0, RALLY)]
    )
    serves = find_serves(timeline, lead=1.0)
    assert [s.side for s in serves] == ["right", "left"]


def test_the_lead_never_moves_a_serve_before_its_formation_starts():
    timeline = frames([(0.0, 1.5, NEAR_SERVES_RIGHT), (1.5, 6.0, RALLY)])
    (serve,) = find_serves(timeline, lead=5.0)
    assert serve.t == 0.0


def test_each_serve_keeps_its_formation_frames_for_identity():
    timeline = frames([(0.0, 2.0, NEAR_SERVES_RIGHT), (2.0, 6.0, RALLY)])
    (serve,) = find_serves(timeline, lead=1.0)
    assert len(serve.stances) == 20
    assert all(timeline[i].feet == NEAR_SERVES_RIGHT for i, _ in serve.stances)
    assert {s.server for _, s in serve.stances} == {0}
