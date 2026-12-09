"""Each player's photo for the title card: their clearest sighting (DESIGN 3.3, 6.6 step 5).

The clearest sighting is the most confident box times its height, among boxes that don't touch
the frame's edges, so a cut-off person is never used.
"""

from dataclasses import dataclass

import pyarrow as pa

from dinkdata.contracts.common import PlayerId


@dataclass(frozen=True)
class Photo:
    frame: int
    box: tuple[float, float, float, float]


def best_photos(table: pa.Table, *, frame_size: tuple[int, int]) -> dict[PlayerId, Photo]:
    """Each named player's clearest sighting, for the photo crop on the title card."""
    width, height = frame_size
    frame = table.column("frame").to_numpy()
    boxes = table.column("box").to_pylist()
    conf = table.column("conf").to_numpy()
    best: dict[PlayerId, tuple[float, Photo]] = {}
    for r, player in enumerate(table.column("player_id").to_pylist()):
        if player is None:
            continue
        x1, y1, x2, y2 = boxes[r]
        if x1 <= 0 or y1 <= 0 or x2 >= width or y2 >= height:
            continue
        score = float(conf[r]) * (y2 - y1)
        if player not in best or score > best[player][0]:
            best[player] = (score, Photo(int(frame[r]), (x1, y1, x2, y2)))
    return {p: s for p, (_, s) in best.items()}
