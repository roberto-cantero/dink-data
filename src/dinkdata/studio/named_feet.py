"""Named foot mode: which rally frames to click, and the clicks to and from `named_foot_labels`
(DESIGN 9).

Named foot clicks are the gold for the reel marker. The marker follows one player through each
clip, so the frames are spread through the rallies, not taken at the serve. The plan puts up to
`count` points evenly through the video's total rally gold time, skipping replays because reels
never pick one, and takes the decoded frame whose timestamp is nearest each point. A longer
rally gets more frames, and no rally gets many. Nothing stores the plan: it comes from the
rally gold each time.

On each frame the labeller names the 4 players p1 to p4 and clicks each one on the floor point
midway between their feet, or marks them hidden or out of frame. `context` gives the page the
rally's gold server and the frame's game, which help the labeller tell the players apart.
`to_table` turns the clicks into a `named_foot_labels` table with each frame's own timestamp,
and `from_table` reads a saved version back.
"""

from collections.abc import Sequence
from typing import NamedTuple

import pyarrow as pa
from pydantic import Field, model_validator

from dinkdata.contracts.common import Frame, PlayerId, Split, StrictModel
from dinkdata.contracts.feet import PLAYERS_PER_FRAME
from dinkdata.contracts.named_feet import NAMED_FOOT_LABELS, NamedFootLabelRow
from dinkdata.contracts.rallies import RallyLabels
from dinkdata.studio.feet import Foot, NothingToSave, nearest_frame

COUNT = 25
"""Rally frames per video. 8 videos give 200 frames, as for foot clicks."""


class NamedFoot(Foot):
    """One named player on one frame."""

    player_id: PlayerId


class FrameMarks(StrictModel):
    frame: Frame
    feet: list[NamedFoot] = Field(max_length=PLAYERS_PER_FRAME)

    @model_validator(mode="after")
    def _once(self) -> "FrameMarks":
        names = [f.player_id for f in self.feet]
        if len(set(names)) != len(names):
            raise ValueError(f"frame {self.frame} names a player more than once")
        return self


class Marks(StrictModel):
    frames: list[FrameMarks]


class FrameContext(NamedTuple):
    """What the page shows next to a frame: the index of the gold game it is in, and the gold
    server of the rally it is in. Either is None outside a game or a rally."""

    game: int | None
    server: PlayerId | None


def plan(gold: RallyLabels, times: Sequence[float], count: int = COUNT) -> list[int]:
    """The frames to click: the frame nearest each of `count` points spread evenly through the
    rally gold's total rally time, without replays. In time order, each frame once."""
    spans = [(r.start_t, r.end_t) for g in gold.games for r in g.rallies if not r.replay]
    total = sum(end - start for start, end in spans)
    if total <= 0 or count < 1:
        return []
    frames = set()
    for i in range(count):
        left = (i + 0.5) * total / count
        for start, end in spans:
            if left <= end - start:
                frames.add(nearest_frame(times, start + left))
                break
            left -= end - start
    return sorted(frames)


def context(gold: RallyLabels, t: float) -> FrameContext:
    """The game and the rally's server at `t`, from the rally gold."""
    for i, game in enumerate(gold.games):
        if game.start_t <= t <= game.end_t:
            servers: list[PlayerId] = [
                r.serve.server for r in game.rallies if r.start_t <= t <= r.end_t
            ]
            return FrameContext(game=i, server=servers[0] if servers else None)
    return FrameContext(game=None, server=None)


def to_table(marks: Marks, times: Sequence[float], split: Split) -> pa.Table:
    """The clicks as a `named_foot_labels` table, each frame's rows in p1 to p4 order. Frames
    with no marks are left out, and a frame with fewer than 4 is kept as unfinished. Raises
    `NothingToSave` when no frame has a mark."""
    seen: set[int] = set()
    rows = []
    for frame in sorted(marks.frames, key=lambda f: f.frame):
        if frame.frame in seen:
            raise ValueError(f"frame {frame.frame} is given twice")
        seen.add(frame.frame)
        if not 0 <= frame.frame < len(times):
            raise ValueError(f"frame {frame.frame} is outside the video's {len(times)} frames")
        rows += [
            NamedFootLabelRow(
                frame=frame.frame,
                t=times[frame.frame],
                player_id=f.player_id,
                x=f.x,
                y=f.y,
                status=f.status,
                split=split,
            )
            for f in sorted(frame.feet, key=lambda f: f.player_id)
        ]
    if not rows:
        raise NothingToSave("no frame has a mark yet")
    table = NAMED_FOOT_LABELS.table(rows)
    errors = NAMED_FOOT_LABELS.errors(table)
    if errors:
        raise ValueError("; ".join(errors))
    return table


def from_table(table: pa.Table) -> Marks:
    """A saved `named_foot_labels` table as marks, frame by frame in file order."""
    frames: dict[int, list[NamedFoot]] = {}
    for row in NAMED_FOOT_LABELS.rows(table):
        frames.setdefault(row.frame, []).append(
            NamedFoot(player_id=row.player_id, status=row.status, x=row.x, y=row.y)
        )
    return Marks(frames=[FrameMarks(frame=f, feet=feet) for f, feet in frames.items()])


def session_frames(planned: Sequence[int], saved: Marks) -> list[FrameMarks]:
    """The planned frames with any saved marks, then saved frames the plan no longer has, for
    instance after the rally gold changed."""
    by_frame = {f.frame: f for f in saved.frames}
    frames = [by_frame.pop(f, FrameMarks(frame=f, feet=[])) for f in planned]
    return frames + sorted(by_frame.values(), key=lambda f: f.frame)
