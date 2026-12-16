"""When the server at a serve is unknown (DESIGN 6.6 step 6, spec decision 4 on #187). Owner: Marti.

The M0 spike (#31) named the server at every serve with all four court corners in frame, but
on a camera that cuts the near corners the near server was often cut off, and named wrong at
7 of the 44 serves where they were seen. So a serve whose server the pipeline can't see clearly
keeps the team's best guess in `server` and gets a `serve.conf` below 0.5. Stats leave it out,
and the eval counts it as unknown, not as a wrong name.

A server is unknown when the formation has no box for them, their box touches the frame edge,
their foot point comes from the hips, or their colour is about as close to their partner's
profile as to their own. The rallies stage reads the first three from players.parquet over
the formation's frames.
"""

from collections.abc import Sequence

from dinkdata.players.foot import BOTTOM_EDGE

UNKNOWN_CONF = 0.25
"""The `serve.conf` cap of a serve whose server is unknown. Anything below 0.5 means unknown."""
MIN_CLEAR_SHARE = 0.5
"""The share of the formation's frames that must show the server clearly. A first guess: one
cut-off frame shouldn't make a server unknown, and a server cut off most of the time is."""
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
