"""Finding serves from where people stand: the rule-based serve detector (DESIGN 6.6 steps 7, 9)."""

import pytest

from dinkdata.court.zones import NET_Y, Point
from dinkdata.players.formation import (
    KITCHEN_FT,
    LONE_KITCHEN_FT,
    MIN_SERVE_GAP_S,
    RECEIVER_FT,
    People,
    find_serves,
    stance,
)

# Near team serves from the right: the near server stands right of centre, which is larger x for
# the near team. The far receiver on the far team's right is at smaller x, just behind its baseline,
# and the receiver's partner waits at the far kitchen line (y 15).
NEAR_SERVES_RIGHT: list[Point] = [(15.0, 43.0), (5.0, 43.0), (5.0, -1.0), (15.0, 14.0)]
# The far team serves from its left (larger x for the far team) to the near receiver on the near
# team's left (smaller x), whose partner waits at the near kitchen line (y 29).
FAR_SERVES_LEFT: list[Point] = [(15.0, 1.0), (5.0, 1.0), (5.0, 45.0), (15.0, 30.0)]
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


def test_the_kitchen_cut_stays_below_the_receiver_cut():
    """A receiver must never count as both back and in front: a retune must keep the order."""
    assert KITCHEN_FT < RECEIVER_FT


def test_a_receivers_partner_only_a_little_in_front_still_waits_at_the_front():
    """The far partner often reads far behind the kitchen line, here 19.5 ft from the net."""
    found = stance([(15.0, 43.0), (5.0, 43.0), (5.0, -2.0), (15.0, 2.5)])
    assert found is not None
    assert (found.half, found.receiver, found.receiver_partner) == ("near", 2, 3)


def test_a_receiver_inside_the_baseline_is_no_formation():
    """Between rallies people often stand a step inside the baseline. A receiver waits on it or
    behind it, so 20 ft from the net is not back far enough."""
    assert stance([(15.0, 43.0), (5.0, 43.0), (5.0, 2.0), (15.0, 14.0)]) is None


def test_a_frame_where_either_team_could_be_serving_is_no_formation():
    """In each half one player stands 23 ft from the net and the other 19.5 ft. Each half fits
    both a serving pair and a receiver with their partner in front, so nobody can say who
    serves."""
    assert stance([(15.0, -1.0), (5.0, 2.5), (5.0, 45.0), (15.0, 41.5)]) is None


def test_a_missing_receiver_is_read_from_their_partner_at_the_front():
    """A low camera often cuts off the near receiver. The far team stands back to serve, and the
    receiver's partner waits in front on the near right, so the serve goes to the near left."""
    found = stance([FAR_SERVES_LEFT[0], FAR_SERVES_LEFT[1], FAR_SERVES_LEFT[3]])
    assert found is not None
    assert (found.half, found.side) == ("far", "left")
    assert (found.server, found.partner) == (0, 1)
    assert (found.receiver, found.receiver_partner) == (None, 2)


def test_three_players_standing_back_is_no_formation():
    """With the receiver's partner missing, either team could be the one serving."""
    assert stance(NEAR_SERVES_RIGHT[:3]) is None


def test_everyone_at_the_kitchen_is_no_formation():
    assert stance(RALLY) is None


def test_a_lone_receiving_player_between_back_and_front_is_no_formation():
    """21 ft from the net is neither the receiver's place nor their partner's."""
    assert stance([*NEAR_SERVES_RIGHT[:2], (5.0, 1.0)]) is None


def test_a_near_server_whose_partner_is_out_of_view_is_still_the_server():
    """A low camera often cuts off a near player. The far receiver is back with their partner in
    front, so the near team serves, to the receiver's side. The one near player stands on that
    side, so they are the server."""
    server, _, receiver, receiver_partner = NEAR_SERVES_RIGHT
    found = stance([server, receiver, receiver_partner])
    assert found is not None
    assert (found.half, found.side) == ("near", "right")
    assert (found.server, found.partner) == (0, None)
    assert (found.receiver, found.receiver_partner) == (1, 2)


def test_a_near_partner_alone_leaves_the_server_out_of_view():
    """The one near player stands on the other side from the serve, so they are the partner."""
    found = stance(NEAR_SERVES_RIGHT[1:])
    assert found is not None
    assert (found.half, found.side) == ("near", "right")
    assert (found.server, found.partner) == (None, 0)
    assert (found.receiver, found.receiver_partner) == (1, 2)


def test_a_lone_near_player_on_the_left_serves_to_the_far_left():
    found = stance([(5.0, 43.0), (15.0, -1.0), (5.0, 14.0)])
    assert found is not None
    assert (found.half, found.side, found.server) == ("near", "left", 0)


def test_a_lone_near_player_who_isnt_back_is_no_formation():
    """18 ft from the net is not where a serving player stands."""
    assert stance([(15.0, 40.0), *NEAR_SERVES_RIGHT[2:]]) is None


def test_a_lone_near_player_needs_the_far_partner_well_in_front():
    """With one serving player seen, the far pair carries the whole reading, so their partner
    must stand closer to the net than with both seen."""
    receiver, y = NEAR_SERVES_RIGHT[2], NET_Y - LONE_KITCHEN_FT
    assert stance([(15.0, 43.0), receiver, (15.0, y + 0.1)]) is not None
    assert stance([(15.0, 43.0), receiver, (15.0, y - 0.1)]) is None
    assert stance([(15.0, 43.0), (5.0, 43.0), receiver, (15.0, y - 0.1)]) is not None


def test_a_lone_near_player_and_no_far_receiver_is_no_formation():
    """Nothing gives the side without the receiver."""
    assert stance([NEAR_SERVES_RIGHT[0], NEAR_SERVES_RIGHT[3]]) is None


def test_a_lone_far_player_is_no_formation():
    """The camera stands behind the near baseline, so the edge never cuts off a far player. A
    far player missing is a missed detection, and the rule for a lone server is near only."""
    assert stance(FAR_SERVES_LEFT[1:]) is None
    assert stance([FAR_SERVES_LEFT[0], *FAR_SERVES_LEFT[2:]]) is None


def test_a_serving_pair_with_nobody_across_the_net_is_no_formation():
    assert stance(NEAR_SERVES_RIGHT[:2]) is None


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
    near_left = [(5.0, 43.0), (15.0, 43.0), (15.0, -1.0), (5.0, 14.0)]
    timeline = frames(
        [(0.0, 6.0, NEAR_SERVES_RIGHT), (6.0, 6.6, RALLY), (6.6, 14.0, near_left)]
        + [(14.0, 16.0, RALLY)]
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


def test_a_player_who_drops_out_of_view_keeps_one_serve():
    """The near receiver is cut off for most of the formation."""
    cut = [FAR_SERVES_LEFT[0], FAR_SERVES_LEFT[1], FAR_SERVES_LEFT[3]]
    timeline = frames([(0.0, 1.0, FAR_SERVES_LEFT), (1.0, 4.0, cut), (4.0, 10.0, RALLY)])
    (serve,) = find_serves(timeline, lead=1.0)
    assert (serve.half, serve.side) == ("far", "left")
    assert serve.conf == pytest.approx(1.0)
    assert {s.receiver for _, s in serve.stances} == {2, None}


def test_the_later_of_two_formations_too_close_for_a_rally_is_the_serve():
    """Players walk through a formation on the way back to their places, then line up for real."""
    timeline = frames(
        [(0.0, 2.0, FAR_SERVES_LEFT), (2.0, 4.0, RALLY), (4.0, 7.0, NEAR_SERVES_RIGHT)]
        + [(7.0, 12.0, RALLY)]
    )
    (serve,) = find_serves(timeline, lead=1.0)
    assert (serve.half, serve.formation_start_t) == ("near", 4.0)


def test_formations_at_least_a_serve_gap_apart_are_both_serves():
    second = 2.0 + MIN_SERVE_GAP_S
    timeline = frames(
        [(0.0, 2.0, FAR_SERVES_LEFT), (2.0, second, RALLY)]
        + [(second, second + 2.0, NEAR_SERVES_RIGHT), (second + 2.0, second + 6.0, RALLY)]
    )
    assert len(find_serves(timeline, lead=1.0)) == 2


def test_the_closest_pair_of_formations_is_settled_first():
    """Formations at 0, 5 and 9 s: the last two are closest, so the middle one goes, and the
    first and last are then far enough apart to both stay."""
    timeline = frames(
        [(0.0, 2.0, FAR_SERVES_LEFT), (2.0, 5.0, RALLY), (5.0, 7.0, NEAR_SERVES_RIGHT)]
        + [(7.0, 9.0, RALLY), (9.0, 11.0, FAR_SERVES_LEFT), (11.0, 15.0, RALLY)]
    )
    assert [s.formation_start_t for s in find_serves(timeline, lead=1.0)] == [0.0, 9.0]


def test_a_serve_keeps_the_times_of_the_formations_dropped_for_it():
    """Game mode reads the pace of every formation, so a dropped one leaves its time behind.
    Formations at 0, 5 and 9.5 s end 2 s later, and the lead is 1 s."""
    timeline = frames(
        [(0.0, 2.0, FAR_SERVES_LEFT), (2.0, 5.0, RALLY), (5.0, 7.0, NEAR_SERVES_RIGHT)]
        + [(7.0, 9.5, RALLY), (9.5, 11.5, FAR_SERVES_LEFT), (11.5, 12.5, RALLY)]
        + [(12.5, 14.5, NEAR_SERVES_RIGHT), (14.5, 18.0, RALLY)]
    )
    every = [1.0, 6.0, 10.5, 13.5]
    serves = find_serves(timeline, lead=1.0)
    kept = [s.t for s in serves]
    dropped = [t for s in serves for t in s.dropped_t]
    assert len(kept) < len(every)
    assert sorted(kept + dropped) == pytest.approx(every, abs=0.11)
    assert all(t < s.t for s in serves for t in s.dropped_t)


NEAR_SERVER_ONLY = [NEAR_SERVES_RIGHT[0], *NEAR_SERVES_RIGHT[2:]]
NEAR_PARTNER_ONLY = NEAR_SERVES_RIGHT[1:]


def test_a_near_partner_who_drops_out_of_view_keeps_one_serve():
    timeline = frames(
        [(0.0, 1.0, NEAR_SERVES_RIGHT), (1.0, 4.0, NEAR_SERVER_ONLY), (4.0, 10.0, RALLY)]
    )
    (serve,) = find_serves(timeline, lead=1.0)
    assert (serve.half, serve.side) == ("near", "right")
    assert serve.conf == pytest.approx(1.0)
    assert {s.server for _, s in serve.stances} == {0}
    assert {s.partner for _, s in serve.stances} == {1, None}


def test_a_lone_player_who_steps_over_the_centre_line_is_one_person_in_one_role():
    """The only near player drifts from the left to the right of centre for half a second. They
    are one person, so the run gives them the role of most of its frames."""
    over: list[Point] = [(10.5, 43.0), *NEAR_SERVES_RIGHT[2:]]
    timeline = frames([(0.0, 2.0, NEAR_PARTNER_ONLY), (2.0, 2.5, over), (2.5, 8.0, RALLY)])
    (serve,) = find_serves(timeline, lead=1.0)
    assert {(s.server, s.partner) for _, s in serve.stances} == {(None, 0)}


def test_a_lone_player_keeps_the_place_they_had_beside_their_partner():
    """Both near players stand right of the centre line, and the server drops out of view. The
    one left is still the partner, by where they stood when both were seen."""
    both: list[Point] = [(18.0, 43.0), (11.0, 43.0), *NEAR_SERVES_RIGHT[2:]]
    timeline = frames([(0.0, 1.0, both), (1.0, 3.0, both[1:]), (3.0, 8.0, RALLY)])
    (serve,) = find_serves(timeline, lead=1.0)
    assert {(s.server, s.partner) for _, s in serve.stances} == {(0, 1), (None, 0)}
