"""Naming the two partners of a team as a pair (DESIGN 6.6 step 2, #297)."""

import numpy as np
import pytest

from dinkdata.contracts.common import PlayerId
from dinkdata.players.pair_names import name_pairs

RED, BLUE = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])


class Team:
    """Rows of the near team p1 and p2, ten sampled frames a second."""

    def __init__(self) -> None:
        self.colour: list[np.ndarray] = []
        self.track: list[int] = []
        self.frames: list[list[int]] = []
        self.names: list[PlayerId | None] = []

    def span(self, frames: int, *people: tuple[PlayerId, np.ndarray, int]) -> None:
        """`frames` frames that show each (name so far, colour, track id)."""
        for _ in range(frames):
            first = len(self.names)
            self.frames.append(list(range(first, first + len(people))))
            for name, colour, track in people:
                self.names.append(name)
                self.colour.append(colour)
                self.track.append(track)

    def named(self) -> list[PlayerId | None]:
        feet = np.tile([10.0, 40.0], (len(self.names), 1))
        colour, track = np.stack(self.colour), np.array(self.track)
        return name_pairs(feet, colour, track, self.frames, self.names)


def test_a_team_whose_rows_would_mostly_swap_swaps_back():
    """For 8 s the partners' colours are clear, and for 12 s they are faint and the other way
    round. One of the two spans has to swap. The longer one keeps its names."""
    team = Team()
    faint_red, faint_blue = np.array([0.1, 0.0, 1.0]), np.array([0.0, 0.1, 1.0])
    team.span(80, ("p1", RED, 1), ("p2", BLUE, 2))
    team.span(120, ("p1", faint_blue, 3), ("p2", faint_red, 4))
    assert team.named() == ["p2", "p1"] * 80 + ["p1", "p2"] * 120


def test_partners_seen_for_a_short_time_keep_their_names():
    """In 3 s there is too little to learn their colours from, so nothing is swapped, though the
    colours are the other way round on the new tracks."""
    team = Team()
    team.span(20, ("p1", RED, 1), ("p2", BLUE, 2))
    team.span(10, ("p1", BLUE, 3), ("p2", RED, 4))
    assert team.named() == ["p1", "p2"] * 30


def test_a_few_frames_of_a_lone_player_keep_their_name():
    """p2 is seen alone for 1 s, on a new track that looks like p1. That is too short to know how
    much a lone player's colours scatter."""
    team = Team()
    team.span(100, ("p1", RED, 1), ("p2", BLUE, 2))
    team.span(10, ("p2", RED, 9))
    assert team.named() == ["p1", "p2"] * 100 + ["p2"] * 10


@pytest.mark.parametrize(("difference", "swaps"), [(0.1, False), (1.0, True)])
def test_partners_dressed_alike_keep_the_names_of_their_tracks(difference: float, swaps: bool):
    """For 2 s the colours are the other way round. Partners in different clothes swap there. When
    the clothes differ less than one frame differs from the next, the tracks decide."""
    rng = np.random.default_rng(297)
    team = Team()

    def look(side: int) -> np.ndarray:
        return np.array([side * difference / 2 + rng.normal(0, 0.1), 0.0, 1.0])

    for side, frames in ((1, 200), (-1, 20), (1, 200)):
        for _ in range(frames):
            team.span(1, ("p1", look(side), 1), ("p2", look(-side), 2))
    middle = ["p2", "p1"] if swaps else ["p1", "p2"]
    assert team.named() == ["p1", "p2"] * 200 + middle * 20 + ["p1", "p2"] * 200
