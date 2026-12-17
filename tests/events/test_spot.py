"""The rule spotter on synthetic ball tracks: kinks, flights lost at a hit, and the net."""

import numpy as np

from dinkdata.contracts.candidates import CANDIDATES
from dinkdata.events.spot import Candidate, candidates_table, spot
from dinkdata.events.view import CourtView
from dinkdata.events.wrists import Wrists
from tests.events.rallies import SERVE_RETURN_THIRD_NET, Shot, play

ACE = play([Shot("p1", 0.0, (6.0, 12.0), 1.1)], seconds=2.5)
RALLY = play(SERVE_RETURN_THIRD_NET, seconds=4.0)
SIZE = (ACE.cam.image_size.width, ACE.cam.image_size.height)


def near(found: list[Candidate], frame: int) -> Candidate | None:
    return next((c for c in found if abs(c.frame - frame) <= 2), None)


def test_a_bounce_seen_in_flight_reads_as_a_bounce():
    found = spot(ACE.ball, CourtView(ACE.cam, SIZE), None)
    first, _ = ACE.truth.bounces[0]

    c = near(found, first)
    assert c is not None and c.p_bounce > c.p_hit and c.p_bounce > 0.5


def test_a_smooth_flight_has_no_candidate_inside_it():
    found = spot(ACE.ball, CourtView(ACE.cam, SIZE), None)
    serve, _ = ACE.truth.hits[0]
    first, _ = ACE.truth.bounces[0]

    inside = [c for c in found if serve + 10 < c.frame < first - 3]
    assert inside == []


def test_a_hit_lost_in_a_gap_is_found_where_the_flights_meet():
    view = CourtView(RALLY.cam, SIZE)
    ret, player = RALLY.truth.hits[1]

    blind = near(spot(RALLY.ball, view, None), ret)
    assert blind is not None and blind.p_hit >= blind.p_bounce and blind.hitter is None
    named = near(spot(RALLY.ball, view, Wrists(RALLY.players)), ret)
    assert named is not None and named.hitter is not None
    assert int(np.argmax(named.hitter)) == int(player[1]) - 1


def test_a_ball_that_stops_in_the_net_is_a_net_candidate_only_with_a_camera():
    assert RALLY.truth.net is not None
    with_camera = near(spot(RALLY.ball, CourtView(RALLY.cam, SIZE), None), RALLY.truth.net)
    without = near(spot(RALLY.ball, CourtView(None, SIZE), None), RALLY.truth.net)

    assert with_camera is not None and with_camera.p_net > with_camera.p_hit
    assert without is not None and without.p_net == 0


def test_candidates_validate_as_the_contract():
    found = spot(RALLY.ball, CourtView(RALLY.cam, SIZE), Wrists(RALLY.players))

    assert CANDIDATES.errors(candidates_table(found)) == []
