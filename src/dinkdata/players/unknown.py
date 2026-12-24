"""When the server at a serve is unknown (DESIGN 6.6 step 6, spec decision 4 on #187). Owner: Marti.

The M0 spike (#31) named the server at every serve with all four court corners in frame, but
on a camera that cuts the near corners the near server was often cut off, and named wrong at
7 of the 44 serves where they were seen. So a serve whose server the pipeline can't see clearly
keeps the team's best guess in `server` and gets a `serve.conf` below 0.5. Stats leave it out,
and the eval counts it as unknown, not as a wrong name.

A server is unknown when the formation has no id for them, when it names them in under half of
its frames, such as when they are out of view, or when their colours fit their partner's profile
better than their own. The rallies stage reads the
formation's frames from the video again for the colour rule, because players.parquet keeps no
colour, and `colour_margins` replays the serves in order with a profile per player updated at
each serve, as the spike did.

Spec decision 4 on #187 also made a server unknown when their box touches the frame edge or
their foot comes from the hips. On dev those two rules marked about 60% of near serves unknown,
with or without all four corners in frame, because a near server stands behind the baseline,
and the serves they marked were named right at 169 of 171. So they were dropped (#189).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from dinkdata.contracts.common import PlayerId
from dinkdata.contracts.games import KNOWN_SERVER_CONF
from dinkdata.players.identity import Profile, assign_pair
from dinkdata.players.serve_check import PARTNER

KNOWN_CONF = KNOWN_SERVER_CONF
"""A `serve.conf` below this means the server is unknown (`Serve.conf`)."""
UNKNOWN_CONF = 0.25
"""The `serve.conf` cap of a serve whose server is unknown, below `KNOWN_CONF`."""
MIN_COLOUR_MARGIN = 0.0
"""A server whose colour margin (`colour_margins`) is below this is unknown: their colours fit
their partner's profile better than their own. Tuned on dev (#189): on 573 detected serves
paired with gold serves within 3 s, higher margins up to 0.2 marked more serves unknown and
left named-serve accuracy within a point. The unknown shares it gave set the ceilings in
docs/EVAL.md."""


@dataclass(frozen=True)
class FormationColours:
    """The colours of one serve's four people, each the mean colour feature over the
    formation's frames, with the ids the tracks gave the server and receiver."""

    server: PlayerId
    receiver: PlayerId | None
    serving: tuple[np.ndarray | None, np.ndarray | None]
    """The server, then their partner. None for one who is out of view. At least one is seen."""
    receiving: np.ndarray | None
    """2 x d: the receiver, then their partner. None when the receiver has no id or
    is out of view."""


def colour_margins(serves: Sequence[FormationColours]) -> list[float]:
    """Each serve's colour margin, in time order: half the gap in summed cosine similarity
    between the pairing that gives the server their named profile and the other one
    (`identity.assign_pair`). It is negative when the server looks more like their partner's
    profile. A team's first sighting enrols its profiles and has nothing to compare, so its
    margin is inf. With one of the two out of view, the margin is half the gap between the seen
    player's similarity to their own profile and to the other one. After each serve both teams'
    profiles take in what they saw, in the order the colours pick, so a wrong name doesn't pull
    one profile toward the other person. A lone player has nobody to be told apart from, so the
    profiles don't learn from them."""
    profiles: dict[PlayerId, Profile] = {}
    margins: list[float] = []
    for serve in serves:
        named = (serve.server, PARTNER[serve.server])
        own, other = serve.serving
        pair = None if own is None or other is None else np.stack([own, other])
        if not all(p in profiles for p in named):
            margins.append(math.inf)
        elif pair is not None:
            order, margin = assign_pair(pair, [profiles[p].vector for p in named])
            margins.append(margin if order == (0, 1) else -margin)
        else:
            margins.append(_lone_margin(serve.serving, [profiles[p].vector for p in named]))
        if pair is not None:
            _learn(profiles, named, pair)
        if serve.receiver is not None and serve.receiving is not None:
            _learn(profiles, (serve.receiver, PARTNER[serve.receiver]), serve.receiving)
    return margins


def _lone_margin(
    serving: tuple[np.ndarray | None, np.ndarray | None], profiles: Sequence[np.ndarray]
) -> float:
    """`colour_margins` for the one serving player in view."""
    seen, own, other = next(
        (f, p, q)
        for f, p, q in zip(serving, profiles, reversed(profiles), strict=True)
        if f is not None
    )
    unit = seen / (np.linalg.norm(seen) or 1.0)
    return float(unit @ own - unit @ other) / 2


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
