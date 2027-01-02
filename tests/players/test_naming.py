"""Naming p1 to p4 across a recording from serves and colour profiles (DESIGN 6.6 steps 2, 5)."""

import numpy as np

from dinkdata.court.zones import Point
from dinkdata.players.naming import Tracked, name_players

COLOUR = {p: np.eye(8, dtype=np.float32)[i] for i, p in enumerate(["p1", "p2", "p3", "p4"])}
"""Each player wears a different colour, one unit vector each."""

# Formation feet by role, team A near and serving from the right (see test_formation).
NEAR_RIGHT: list[Point] = [(15.0, 43.0), (5.0, 43.0), (5.0, -1.0), (15.0, 14.0)]
NEAR_LEFT: list[Point] = [(5.0, 43.0), (15.0, 43.0), (15.0, -1.0), (5.0, 14.0)]
RALLY_NEAR_FAR: list[Point] = [(6.0, 29.0), (14.0, 30.0), (5.0, 15.0), (15.0, 16.0)]


class Recording:
    """Rows of a synthetic recording, ten sampled frames a second."""

    def __init__(self) -> None:
        self.frame: list[int] = []
        self.t: list[float] = []
        self.feet: list[Point] = []
        self.colour: list[np.ndarray] = []
        self.track: list[int] = []
        self.truth: list[str | None] = []
        self._t = 0.0

    def span(self, seconds: float, people: list[tuple[str | None, Point, int]]) -> None:
        """`seconds` of frames showing each (player, foot, track id)."""
        for _ in range(round(seconds * 10)):
            for player, foot, track in people:
                self.frame.append(round(self._t * 10))
                self.t.append(round(self._t, 3))
                self.feet.append(foot)
                self.colour.append(COLOUR[player] if player else np.ones(8, dtype=np.float32))
                self.track.append(track)
                self.truth.append(player)
            self._t += 0.1

    def tracked(self) -> Tracked:
        return Tracked(
            frame=np.array(self.frame),
            t=np.array(self.t),
            feet=np.array(self.feet, dtype=np.float64),
            colour=np.stack(self.colour),
            track=np.array(self.track),
        )


def roles(
    order: list[str], feet: list[Point], tracks: list[int]
) -> list[tuple[str | None, Point, int]]:
    return list(zip(order, feet, tracks, strict=True))  # type: ignore[arg-type]


def test_the_first_server_is_p1_their_partner_p2_and_the_receiver_p3():
    rec = Recording()
    rec.span(3.0, roles(["p1", "p2", "p3", "p4"], NEAR_RIGHT, [1, 2, 3, 4]))
    rec.span(5.0, roles(["p1", "p2", "p3", "p4"], RALLY_NEAR_FAR, [1, 2, 3, 4]))
    ids = name_players(rec.tracked())
    assert ids == rec.truth


def test_ids_follow_colour_when_teams_switch_ends():
    """After the switch team B stands near and p3 serves from the near right."""
    rec = Recording()
    rec.span(3.0, roles(["p1", "p2", "p3", "p4"], NEAR_RIGHT, [1, 2, 3, 4]))
    rec.span(5.0, roles(["p1", "p2", "p3", "p4"], RALLY_NEAR_FAR, [1, 2, 3, 4]))
    rec.span(3.0, roles(["p3", "p4", "p1", "p2"], NEAR_RIGHT, [5, 6, 7, 8]))
    rec.span(5.0, roles(["p3", "p4", "p1", "p2"], RALLY_NEAR_FAR, [5, 6, 7, 8]))
    # p3 wins the point and serves again from the near left.
    rec.span(3.0, roles(["p3", "p4", "p2", "p1"], NEAR_LEFT, [9, 10, 11, 12]))
    assert name_players(rec.tracked()) == rec.truth


def test_partners_who_swap_sides_keep_their_ids():
    """p1 wins a point and serves again from the left, so p1 and p2 swapped places."""
    rec = Recording()
    rec.span(3.0, roles(["p1", "p2", "p3", "p4"], NEAR_RIGHT, [1, 2, 3, 4]))
    rec.span(5.0, roles(["p1", "p2", "p3", "p4"], RALLY_NEAR_FAR, [1, 2, 3, 4]))
    rec.span(3.0, roles(["p1", "p2", "p4", "p3"], NEAR_LEFT, [5, 6, 7, 8]))
    assert name_players(rec.tracked()) == rec.truth


def test_a_spectator_in_a_half_with_two_players_gets_no_id():
    rec = Recording()
    rec.span(
        3.0, [*roles(["p1", "p2", "p3", "p4"], NEAR_RIGHT, [1, 2, 3, 4]), (None, (24.0, 50.0), 9)]
    )
    rec.span(5.0, roles(["p1", "p2", "p3", "p4"], RALLY_NEAR_FAR, [1, 2, 3, 4]))
    assert name_players(rec.tracked()) == rec.truth


def test_a_track_keeps_its_majority_id_through_a_frame_that_looks_like_the_partner():
    rec = Recording()
    rec.span(3.0, roles(["p1", "p2", "p3", "p4"], NEAR_RIGHT, [1, 2, 3, 4]))
    rec.span(5.0, roles(["p1", "p2", "p3", "p4"], RALLY_NEAR_FAR, [1, 2, 3, 4]))
    # One frame where p1 and p2 look like each other, say from a shadow.
    first_rally_row = 30 * 4
    rec.colour[first_rally_row], rec.colour[first_rally_row + 1] = COLOUR["p2"], COLOUR["p1"]
    assert name_players(rec.tracked()) == rec.truth


def test_without_a_serve_nobody_is_named():
    rec = Recording()
    rec.span(5.0, roles(["p1", "p2", "p3", "p4"], RALLY_NEAR_FAR, [1, 2, 3, 4]))
    assert name_players(rec.tracked()) == [None] * len(rec.truth)


def test_a_frame_with_nobody_in_one_half_names_the_other_half():
    """Seen in a real recording: the far team walks off court between games."""
    rec = Recording()
    rec.span(3.0, roles(["p1", "p2", "p3", "p4"], NEAR_RIGHT, [1, 2, 3, 4]))
    rec.span(1.0, roles(["p1", "p2"], RALLY_NEAR_FAR[:2], [1, 2]))
    assert name_players(rec.tracked()) == rec.truth


# The far team serving: its right is smaller x. The near receiver stands diagonal, on the near
# team's right (larger x), and the receiver's partner waits at the near kitchen line.
FAR_RIGHT: list[Point] = [(5.0, 1.0), (15.0, 1.0), (15.0, 45.0), (5.0, 30.0)]
FAR_LEFT: list[Point] = [(15.0, 1.0), (5.0, 1.0), (5.0, 45.0), (15.0, 30.0)]
TRACK = {"p1": 1, "p2": 2, "p3": 3, "p4": 4}


def serve(rec: Recording, order: list[str], feet: list[Point]) -> None:
    """A serve formation by `order` (server, partner, receiver, receiver's partner), then a
    rally."""
    rec.span(3.0, roles(order, feet, [TRACK[p] for p in order]))
    rec.span(5.0, roles(["p1", "p2", "p3", "p4"], RALLY_NEAR_FAR, [1, 2, 3, 4]))


def test_a_false_serve_before_the_first_serve_doesnt_swap_the_ids():
    """Seen on a real recording (K7). Before the first serve the far team stands in a serve
    formation with p4 on its right. p1 then serves at 0-0-2 and loses, p3 serves twice, p4
    serves as server 2 and loses, and p1 serves again. Those serves fit the rules only if p1's
    serve started the game."""
    rec = Recording()
    serve(rec, ["p4", "p3", "p1", "p2"], FAR_RIGHT)
    serve(rec, ["p1", "p2", "p3", "p4"], NEAR_RIGHT)
    serve(rec, ["p3", "p4", "p1", "p2"], FAR_RIGHT)
    serve(rec, ["p3", "p4", "p2", "p1"], FAR_LEFT)
    serve(rec, ["p4", "p3", "p1", "p2"], FAR_RIGHT)
    serve(rec, ["p1", "p2", "p4", "p3"], NEAR_RIGHT)
    assert name_players(rec.tracked()) == rec.truth


def test_a_rule_break_after_the_first_serve_doesnt_rename_the_players():
    """p1 serves at 0-0-2 and loses. p3 wins, then serves again without swapping sides with p4,
    a rule break. The ids still come from p1's serve."""
    rec = Recording()
    serve(rec, ["p1", "p2", "p3", "p4"], NEAR_RIGHT)
    serve(rec, ["p3", "p4", "p1", "p2"], FAR_RIGHT)
    serve(rec, ["p3", "p4", "p1", "p2"], FAR_RIGHT)
    serve(rec, ["p3", "p4", "p2", "p1"], FAR_LEFT)
    serve(rec, ["p4", "p3", "p1", "p2"], FAR_RIGHT)
    serve(rec, ["p1", "p2", "p4", "p3"], NEAR_RIGHT)
    serve(rec, ["p1", "p2", "p3", "p4"], NEAR_LEFT)
    serve(rec, ["p2", "p1", "p4", "p3"], NEAR_LEFT)
    assert name_players(rec.tracked()) == rec.truth


def cut_serve(rec: Recording, order: list[str], feet: list[Point]) -> None:
    """A serve formation with the receiver out of view, then a rally."""
    server, partner, _, receiver_partner = roles(order, feet, [TRACK[p] for p in order])
    rec.span(3.0, [server, partner, receiver_partner])
    rec.span(5.0, roles(["p1", "p2", "p3", "p4"], RALLY_NEAR_FAR, [1, 2, 3, 4]))


def test_a_serve_with_the_receiver_out_of_view_names_the_others():
    rec = Recording()
    serve(rec, ["p1", "p2", "p3", "p4"], NEAR_RIGHT)
    cut_serve(rec, ["p3", "p4", "p1", "p2"], FAR_RIGHT)
    cut_serve(rec, ["p3", "p4", "p2", "p1"], FAR_LEFT)
    assert name_players(rec.tracked()) == rec.truth


def test_a_first_serve_with_the_receiver_out_of_view_still_names_p1():
    """All four colour profiles come from the first serve that shows all four players. The
    first server stays p1, though their serve shows only three."""
    rec = Recording()
    cut_serve(rec, ["p1", "p2", "p3", "p4"], NEAR_RIGHT)
    serve(rec, ["p3", "p4", "p1", "p2"], FAR_RIGHT)
    serve(rec, ["p3", "p4", "p2", "p1"], FAR_LEFT)
    serve(rec, ["p4", "p3", "p1", "p2"], FAR_RIGHT)
    serve(rec, ["p1", "p2", "p4", "p3"], NEAR_RIGHT)
    assert name_players(rec.tracked()) == rec.truth


def test_without_a_serve_that_shows_all_four_nobody_is_named():
    rec = Recording()
    cut_serve(rec, ["p1", "p2", "p3", "p4"], NEAR_RIGHT)
    assert name_players(rec.tracked()) == [None] * len(rec.truth)


def lone_serve(rec: Recording, order: list[str], feet: list[Point], seen: str) -> None:
    """A near serve that shows only `seen` of the serving team, then a rally."""
    people = roles(order, feet, [TRACK[p] for p in order])
    rec.span(3.0, [p for p in people if p[0] in (seen, *order[2:])])
    rec.span(5.0, roles(["p1", "p2", "p3", "p4"], RALLY_NEAR_FAR, [1, 2, 3, 4]))


def test_a_serve_that_shows_one_of_the_serving_team_names_the_others():
    """p1's side serves with only p1 in view, then with only p2."""
    rec = Recording()
    serve(rec, ["p1", "p2", "p3", "p4"], NEAR_RIGHT)
    serve(rec, ["p3", "p4", "p1", "p2"], FAR_RIGHT)
    lone_serve(rec, ["p1", "p2", "p3", "p4"], NEAR_RIGHT, "p1")
    lone_serve(rec, ["p1", "p2", "p4", "p3"], NEAR_LEFT, "p2")
    assert name_players(rec.tracked()) == rec.truth


def test_a_first_serve_with_the_server_out_of_view_still_names_p1():
    """The first server is never seen at their serve. Their partner is, so the server is the
    other one of the pair, and stays p1."""
    rec = Recording()
    lone_serve(rec, ["p1", "p2", "p3", "p4"], NEAR_RIGHT, "p2")
    serve(rec, ["p3", "p4", "p1", "p2"], FAR_RIGHT)
    serve(rec, ["p3", "p4", "p2", "p1"], FAR_LEFT)
    serve(rec, ["p4", "p3", "p1", "p2"], FAR_RIGHT)
    serve(rec, ["p1", "p2", "p4", "p3"], NEAR_RIGHT)
    assert name_players(rec.tracked()) == rec.truth


def test_a_lone_player_who_crosses_the_centre_line_doesnt_enrol_as_two_people():
    """The recording's only serve shows one near player on both sides of the centre line. That
    is three people, so nobody is named."""
    rec = Recording()
    lone = roles(["p2", "p3", "p4"], NEAR_RIGHT[1:], [2, 3, 4])
    rec.span(2.0, lone)
    rec.span(1.0, [("p2", (10.5, 43.0), 2), *lone[1:]])
    rec.span(5.0, roles(["p1", "p2", "p3", "p4"], RALLY_NEAR_FAR, [1, 2, 3, 4]))
    assert name_players(rec.tracked()) == [None] * len(rec.truth)


def test_a_track_that_jumps_to_the_partner_doesnt_swap_the_ids():
    """Seen on dev (#297). p1 and p2 cross, and each one's track goes on with the other. Later
    they cross again and the tracks jump back."""
    rec = Recording()
    order = ["p1", "p2", "p3", "p4"]
    rec.span(3.0, roles(order, NEAR_RIGHT, [1, 2, 3, 4]))
    rec.span(20.0, roles(order, RALLY_NEAR_FAR, [1, 2, 3, 4]))
    rec.span(10.0, roles(order, RALLY_NEAR_FAR, [2, 1, 3, 4]))
    rec.span(20.0, roles(order, RALLY_NEAR_FAR, [1, 2, 3, 4]))
    assert name_players(rec.tracked()) == rec.truth


def test_a_new_track_gets_the_name_its_partners_track_leaves_over():
    """Seen on dev (#297). p3 leaves the picture and comes back on a new track that looks like p4
    for a second. p4's track went on all the time, so the new one is p3."""
    rec = Recording()
    order = ["p1", "p2", "p3", "p4"]
    rec.span(3.0, roles(order, NEAR_RIGHT, [1, 2, 3, 4]))
    rec.span(20.0, roles(order, RALLY_NEAR_FAR, [1, 2, 3, 4]))
    p1, p2, p3, p4 = roles(order, RALLY_NEAR_FAR, [1, 2, 9, 4])
    rec.span(2.0, [p1, p2, p4])
    unclear = len(rec.truth)
    rec.span(1.0, [p1, p2, p4, p3])
    for row in range(unclear, len(rec.truth)):
        if rec.truth[row] == "p3":
            rec.colour[row] = COLOUR["p4"]
    assert name_players(rec.tracked()) == rec.truth
