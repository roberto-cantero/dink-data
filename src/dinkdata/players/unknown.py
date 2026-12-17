"""When the server at a serve is unknown (DESIGN 6.6 step 6, spec decision 4 on #187). Owner: Marti.

The M0 spike (#31) named the server at every serve with all four court corners in frame, but
on a camera that cuts the near corners the near server was often cut off, and named wrong at
7 of the 44 serves where they were seen. So a serve whose server the pipeline can't see clearly
keeps the team's best guess in `server` and gets a `serve.conf` below 0.5. Stats leave it out,
and the eval counts it as unknown, not as a wrong name.

A server is unknown when the formation has no box for them, their box touches the frame edge,
their foot point comes from the hips, or their colour is about as close to their partner's
profile as to their own. The rallies stage reads the first three from players.parquet over
the formation's frames. For the colour rule it reads the formation's frames from the video again,
because players.parquet keeps no colour, and `colour_margins` replays the serves in order with
a profile per player updated at each serve, as the spike did.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from dinkdata.contracts.common import PlayerId
from dinkdata.players.foot import BOTTOM_EDGE
from dinkdata.players.identity import Profile, assign_pair
from dinkdata.players.serve_check import PARTNER

UNKNOWN_CONF = 0.25
"""The `serve.conf` cap of a serve whose server is unknown. Anything below 0.5 means unknown."""
MIN_CLEAR_SHARE = 0.5
"""The share of the formation's frames that must show the server clearly. A first guess: one
cut-off frame shouldn't make a server unknown, and a server cut off most of the time is."""
MIN_COLOUR_MARGIN = 0.05
"""A server whose colour margin (`colour_margins`) is below this is unknown. A first guess, to be
tuned on dev so that named serves reach 95%."""
EDGE_SHARE = BOTTOM_EDGE
"""A box within this share of the frame's width or height of an edge touches it."""


def touches_edge(box: Sequence[float], frame_size: tuple[int, int]) -> bool:
    """Whether a box, x1, y1, x2, y2 in pixels, touches an edge of a frame of (width, height)."""
    width, height = frame_size
    x1, y1, x2, y2 = box
    dx, dy = width * EDGE_SHARE, height * EDGE_SHARE
    return x1 <= dx or y1 <= dy or x2 >= width - dx or y2 >= height - dy


def clearly_seen(box: Sequence[float], estimated_foot: bool, frame_size: tuple[int, int]) -> bool:
    """Whether one sighting shows a person whole: their box clear of the frame's edges and their
    foot point from the ankles or the box, not the hips."""
    return not estimated_foot and not touches_edge(box, frame_size)


@dataclass(frozen=True)
class FormationColours:
    """The colours of one serve's four people, each the mean colour feature over the
    formation's frames, with the ids the tracks gave the server and receiver."""

    server: PlayerId
    receiver: PlayerId | None
    serving: np.ndarray
    """2 x d: the server, then their partner."""
    receiving: np.ndarray | None
    """2 x d: the receiver, then their partner. None when the receiver has no id."""


def colour_margins(serves: Sequence[FormationColours]) -> list[float]:
    """Each serve's colour margin, in time order: half the gap in summed cosine similarity
    between the pairing that gives the server their named profile and the other one
    (`identity.assign_pair`). It is negative when the server looks more like their partner's
    profile. A team's first sighting enrols its profiles and has nothing to compare, so its
    margin is inf. After each serve both teams' profiles take in what they saw, in the order the
    colours pick, so a wrong name doesn't pull one profile toward the other person."""
    profiles: dict[PlayerId, Profile] = {}
    margins: list[float] = []
    for serve in serves:
        named = (serve.server, PARTNER[serve.server])
        if all(p in profiles for p in named):
            order, margin = assign_pair(serve.serving, [profiles[p].vector for p in named])
            margins.append(margin if order == (0, 1) else -margin)
        else:
            margins.append(math.inf)
        _learn(profiles, named, serve.serving)
        if serve.receiver is not None and serve.receiving is not None:
            _learn(profiles, (serve.receiver, PARTNER[serve.receiver]), serve.receiving)
    return margins


def _learn(
    profiles: dict[PlayerId, Profile], named: tuple[PlayerId, PlayerId], pair: np.ndarray
) -> None:
    """Add a team's two features to its profiles, enrolling them on the first sighting."""
    if not all(p in profiles for p in named):
        for player, feature in zip(named, pair, strict=True):
            profiles[player] = Profile.of([feature])
        return
    order, _ = assign_pair(pair, [profiles[p].vector for p in named])
    for k, feature in zip(order, pair, strict=True):
        profiles[named[k]].add(feature)
