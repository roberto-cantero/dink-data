"""The server names of a game, chosen together from clothing colours (#264)."""

from dataclasses import replace

import numpy as np
import pytest

from dinkdata.contracts.common import PlayerId, Side, team_of
from dinkdata.players.rallies import ServeCall
from dinkdata.players.serve_check import PARTNER
from dinkdata.players.server_names import FormationColours, name_servers

RED, BLUE, GREEN, WHITE = np.eye(4)
WEARS: dict[PlayerId, np.ndarray] = {"p1": RED, "p2": BLUE, "p3": GREEN, "p4": WHITE}
RECEIVER: dict[PlayerId, PlayerId] = {"p1": "p3", "p2": "p3", "p3": "p1", "p4": "p1"}

Serve = tuple[ServeCall, FormationColours]


def serve(
    t: float, wears: PlayerId, side: Side = "right", *, tracks: PlayerId | None = None,
    conf: float = 0.9, hidden: str = "", looks: dict[str, np.ndarray] | None = None,
) -> Serve:  # fmt: skip
    """A serve by the player who wears `wears`' clothes. `tracks` is the name the tracks give, by
    default the same. `looks` replaces what one of the four roles looks like, and `hidden` lists
    the roles nobody saw. Team A plays near."""
    receiver = RECEIVER[wears]
    seen = {
        "server": WEARS[wears],
        "partner": WEARS[PARTNER[wears]],
        "receiver": WEARS[receiver],
        "receiver_partner": WEARS[PARTNER[receiver]],
    } | (looks or {})
    call = ServeCall(
        t=t,
        server=tracks or wears,
        side=side,
        half="near" if team_of(wears) == "A" else "far",
        frame=round(t * 30),
        receiver=receiver,
        conf=conf,
        team_conf=conf,
        formation_start_t=t - 2,
    )
    colours = {role: None if role in hidden.split() else c for role, c in seen.items()}
    return call, FormationColours(**colours)


def named(*serves: Serve) -> list[tuple[PlayerId, bool]]:
    """Each serve's server, and whether they are known."""
    calls, colours = zip(*serves, strict=True)
    return [(c.server, c.server_known) for c in name_servers(calls, colours)]


def between(a: np.ndarray, b: np.ndarray, share: float) -> np.ndarray:
    """A colour that is mostly `a` when `share` is near 1."""
    mixed = share * a + (1 - share) * b
    return mixed / np.linalg.norm(mixed)


ALIKE = between(RED, BLUE, 0.5)
"""Red and blue in equal parts, so it looks like neither partner more than the other."""
UNCLEAR = {"server": ALIKE, "partner": ALIKE}
ALIKE_RECEIVERS = {"receiver": ALIKE, "receiver_partner": ALIKE}


def opening() -> list[Serve]:
    """p1 serves and loses, p3 serves twice, then p4 serves and loses."""
    return [
        serve(0, "p1"),
        serve(20, "p3"),
        serve(40, "p3", "left"),
        serve(60, "p4", "right"),
    ]


def test_a_clear_colour_match_names_the_server_though_it_breaks_the_rules():
    """After p1 wins a point, the rules want p1 to serve again from the left. p2 serves from the
    right in p2's clothes, and the tracks call them p1."""
    serves = [
        *opening(),
        serve(80, "p1"),
        serve(100, "p2", tracks="p1"),
        serve(120, "p3"),
    ]
    assert named(*serves)[5] == ("p2", True)


def test_the_rules_settle_a_tie_between_two_clear_serves():
    """A server who wins the point serves again from the other side. p1 serves before and after
    the tie, so p1 served it too."""
    tied = serve(100, "p1", "left", looks=UNCLEAR)
    serves = [*opening(), serve(80, "p1"), tied, serve(120, "p1"), serve(140, "p2")]
    assert named(*serves)[5] == ("p1", True)


def test_a_tie_the_rules_cant_settle_stays_unknown():
    """The game's first server may be either partner."""
    first = serve(0, "p1", looks=UNCLEAR)
    serves = [first, serve(20, "p3"), serve(40, "p3", "left"), serve(60, "p1", "left")]
    names = named(*serves)
    assert [known for _, known in names] == [False, True, True, True]
    assert team_of(names[0][0]) == "A"


def test_the_rules_never_settle_a_serve_next_to_another_unclear_one():
    """The rules would settle the first of the two, if they could trust the second."""
    serves = [
        *opening(),
        serve(80, "p1"),
        serve(100, "p1", "left", looks=UNCLEAR),
        serve(120, "p1", looks=UNCLEAR),
        serve(140, "p2"),
    ]
    assert [known for _, known in named(*serves)[5:7]] == [False, False]


def test_the_rules_never_settle_a_serve_next_to_one_whose_team_isnt_sure():
    serves = [
        *opening(),
        serve(80, "p1"),
        serve(100, "p1", "left", looks=UNCLEAR),
        serve(120, "p1", conf=0.4),
        serve(140, "p2"),
    ]
    assert named(*serves)[5][1] is False


def test_a_tie_where_the_colours_lean_against_the_rules_stays_unknown():
    """The rules want p1, as in the tie they settle, but the colours lean to p2."""
    lean = {"server": between(BLUE, RED, 0.505), "partner": between(RED, BLUE, 0.505)}
    tied = serve(100, "p1", "left", looks=lean)
    serves = [*opening(), serve(80, "p1"), tied, serve(120, "p1"), serve(140, "p2")]
    assert named(*serves)[5][1] is False


def test_a_wrong_first_name_is_put_right_by_the_serves_after_it():
    """One serve at a time, the first one would set the profiles."""
    serves = [
        serve(0, "p1", tracks="p2"),
        serve(20, "p3"),
        serve(40, "p1"),
        serve(60, "p3"),
        serve(80, "p1"),
    ]
    assert [name for name, _ in named(*serves)] == ["p1", "p3", "p1", "p3", "p1"]


def test_an_unknown_receiver_has_no_say_in_which_partner_is_p1():
    """p2 serves twice and receives three times without an id."""
    p2_receives = {"receiver": BLUE, "receiver_partner": RED}
    receives = [
        (replace(call, receiver=None), colours)
        for call, colours in (serve(20 * i, "p3", looks=p2_receives) for i in range(3))
    ]
    names = named(*receives, serve(60, "p2"), serve(80, "p2", "left"))
    assert [name for name, _ in names[3:]] == ["p2", "p2"]


def test_a_server_in_few_frames_is_known_when_the_colours_are_clear():
    """The camera cuts the server off in most frames, so the tracks name them in few."""
    call, colours = serve(40, "p1", "left")
    rare = replace(call, conf=0.2), colours
    assert named(serve(0, "p1"), serve(20, "p3"), rare, serve(60, "p3"))[2] == ("p1", True)


def test_a_partner_seen_alone_names_the_server():
    alone = serve(40, "p1", "left", tracks="p2", hidden="server")
    assert named(serve(0, "p1"), serve(20, "p3"), alone, serve(60, "p3"))[2] == ("p1", True)


def test_a_server_seen_alone_is_named():
    alone = serve(40, "p1", "left", tracks="p2", hidden="partner")
    assert named(serve(0, "p1"), serve(20, "p3"), alone, serve(60, "p3"))[2] == ("p1", True)


def test_a_serve_whose_team_isnt_sure_has_an_unknown_server():
    unsure = serve(40, "p1", "left", conf=0.4)
    assert named(serve(0, "p1"), serve(20, "p3"), unsure, serve(60, "p3"))[2] == ("p1", False)


def test_a_known_server_is_as_sure_as_the_serving_team_and_the_team_stays():
    serves = [serve(0, "p1"), serve(20, "p3"), serve(40, "p1", conf=0.7), serve(60, "p3")]
    calls, colours = zip(*serves, strict=True)
    out = name_servers(calls, colours)
    assert [c.conf for c in out] == [0.9, 0.9, 0.7, 0.9]
    assert [c.team_conf for c in out] == [c.team_conf for c in calls]


def test_partners_dressed_alike_leave_every_server_of_that_team_unknown():
    serves = [
        serve(0, "p1", looks=UNCLEAR | {"receiver": GREEN}),
        serve(20, "p3", looks=ALIKE_RECEIVERS),
        serve(40, "p1", looks=UNCLEAR),
        serve(60, "p3", looks=ALIKE_RECEIVERS),
    ]
    assert [known for _, known in named(*serves)] == [False, True, False, True]


def test_a_team_seen_together_once_keeps_the_names_of_its_tracks():
    """There is no other serve to compare its colours with."""
    assert named(serve(0, "p1")) == [("p1", True)]
    assert named(serve(0, "p1", conf=0.4)) == [("p1", False)]


def test_each_game_is_named_on_its_own():
    """The players change shirts and ends between games, so the first game's colours say nothing
    about the second."""
    swapped = {"server": BLUE, "partner": RED}
    second = [serve(1000 + 20 * i, "p1", looks=swapped, tracks="p1") for i in range(4)]
    first = [serve(20 * i, "p1") for i in range(4)]
    assert named(*first, *second) == [("p1", True)] * 8


def test_a_colour_that_isnt_a_number_leaves_the_servers_unknown():
    broken = serve(20, "p1", "left", looks={"server": np.full(4, np.nan)})
    names = named(serve(0, "p1"), broken, serve(40, "p1"), serve(60, "p1", "left"))
    assert [known for _, known in names] == [False] * 4


def test_no_serves_give_no_names():
    assert name_servers([], []) == []


def test_every_serve_needs_its_colours():
    call, _ = serve(0, "p1")
    with pytest.raises(ValueError):
        name_servers([call], [])
