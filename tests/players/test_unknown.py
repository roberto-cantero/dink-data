"""When the server at a serve is unknown: the colour rule (spec decision 4 on #187)."""

import math

import numpy as np
import pytest

from dinkdata.players.unknown import (
    FormationColours,
    colour_margins,
)

RED, BLUE, GREEN, WHITE = np.eye(4)


def seen(server, serving, receiver=None, receiving=None):
    return FormationColours(
        server=server,
        receiver=receiver,
        serving=tuple(serving),
        receiving=None if receiving is None else np.stack(receiving),
    )


def test_the_first_sighting_of_a_team_has_nothing_to_compare_and_is_known():
    assert colour_margins([seen("p1", [RED, BLUE])]) == [math.inf]


def test_partners_in_different_colours_named_right_get_a_wide_margin():
    margins = colour_margins([seen("p1", [RED, BLUE]), seen("p2", [BLUE, RED])])
    assert margins[1] == pytest.approx(1.0)


def test_a_server_who_looks_like_their_partner_gets_a_negative_margin():
    """The tracks call the serve p1's, but the server wears p2's colour."""
    margins = colour_margins([seen("p1", [RED, BLUE]), seen("p1", [BLUE, RED])])
    assert margins[1] == pytest.approx(-1.0)


def test_partners_dressed_alike_get_a_margin_near_zero():
    alike = (RED + 0.05 * BLUE) / np.linalg.norm(RED + 0.05 * BLUE)
    margins = colour_margins([seen("p1", [RED, alike]), seen("p1", [RED, alike])])
    assert abs(margins[1]) < 0.1


def test_the_receiving_team_enrols_its_profiles_too():
    first = seen("p1", [RED, BLUE], receiver="p3", receiving=[GREEN, WHITE])
    margins = colour_margins([first, seen("p4", [WHITE, GREEN])])
    assert margins[1] == pytest.approx(1.0)


def test_profiles_follow_the_colours_not_a_wrong_name():
    """A serve named p1 in p2's colours adds to p2's profile, so p1's stays red."""
    margins = colour_margins(
        [seen("p1", [RED, BLUE]), seen("p1", [BLUE, RED]), seen("p1", [RED, BLUE])]
    )
    assert margins[2] == pytest.approx(1.0)


def test_a_server_seen_without_their_partner_is_checked_against_both_profiles():
    """Half the gap between the server's own profile and their partner's."""
    first = seen("p1", [RED, BLUE])
    assert colour_margins([first, seen("p1", [RED, None])])[1] == pytest.approx(0.5)
    assert colour_margins([first, seen("p1", [BLUE, None])])[1] == pytest.approx(-0.5)


def test_a_partner_seen_without_the_server_is_checked_the_same_way():
    first = seen("p1", [RED, BLUE])
    assert colour_margins([first, seen("p1", [None, BLUE])])[1] == pytest.approx(0.5)


def test_a_lone_player_never_enrols_or_teaches_a_profile():
    """A lone first sighting has nothing to compare. The next one, with both seen, is then the
    team's first sighting."""
    margins = colour_margins(
        [seen("p1", [BLUE, None]), seen("p1", [RED, BLUE]), seen("p1", [RED, BLUE])]
    )
    assert margins[:2] == [math.inf, math.inf]
    assert margins[2] == pytest.approx(1.0)
