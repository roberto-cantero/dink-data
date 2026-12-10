"""Foot mode: which serve frames to click, and the clicks to and from `foot_labels` (DESIGN 9).

Foot clicks measure foot error, the distance between the pipeline's foot points and where the
players stand. The frames are serve formations, because the serve detector reads foot points
there. For up to `count` serves spread evenly over the video's rally gold, the plan takes the
decoded frame whose timestamp is nearest to `LEAD_S` before the serve, the middle of the
formation window. Nothing stores the plan: it comes from the rally gold each time.

On each frame the labeller clicks the 4 players, in no order, on the floor point midway
between each player's feet, or marks a player hidden or out of frame. `to_table` turns the
clicks into a `foot_labels` table with each frame's own timestamp, and `from_table` reads a
saved version back.
"""

import bisect
from collections.abc import Mapping, Sequence

import pyarrow as pa
from pydantic import Field, model_validator

from dinkdata.contracts.catalog import CatalogRow
from dinkdata.contracts.common import Frame, Split, StrictModel
from dinkdata.contracts.feet import FOOT_LABELS, PLAYERS_PER_FRAME, FootLabelRow, FootStatus
from dinkdata.contracts.rallies import RallyLabels
from dinkdata.players.serve_check import FORMATION_WINDOW

LEAD_S = -sum(FORMATION_WINDOW) / 2
"""Seconds before a serve: the middle of the formation window the serve detector reads."""
COUNT = 25
"""Serve frames per video. 8 videos give the 200 frames of DESIGN section 9."""


class Foot(StrictModel):
    """One player on one frame."""

    status: FootStatus
    x: float | None = Field(default=None, allow_inf_nan=False, description="Video pixels.")
    y: float | None = Field(default=None, allow_inf_nan=False, description="Video pixels.")

    @model_validator(mode="after")
    def _click(self) -> "Foot":
        if (self.x is None) != (self.y is None):
            raise ValueError("a click has both x and y")
        if (self.x is not None) != (self.status == "visible"):
            raise ValueError("only a visible player has a click, and every visible one has one")
        return self


class FrameMarks(StrictModel):
    frame: Frame
    feet: list[Foot] = Field(max_length=PLAYERS_PER_FRAME)


class Marks(StrictModel):
    frames: list[FrameMarks]


class NothingToSave(ValueError):
    """No frame has a mark yet."""


def nearest_frame(times: Sequence[float], t: float) -> int:
    """The index of the frame whose timestamp is nearest to `t`. `times` rise."""
    i = bisect.bisect_left(times, t)
    if i == 0:
        return 0
    if i == len(times):
        return len(times) - 1
    return i if times[i] - t < t - times[i - 1] else i - 1


def plan(gold: RallyLabels, times: Sequence[float], count: int = COUNT) -> list[int]:
    """The frames to click: for up to `count` serves spread evenly through the rally gold,
    the frame nearest `LEAD_S` before each serve. In time order, each frame once."""
    serves = sorted(r.start_t for g in gold.games for r in g.rallies)
    if len(serves) > count:
        if count == 1:
            serves = [serves[len(serves) // 2]]
        else:
            step = (len(serves) - 1) / (count - 1)
            serves = [serves[round(i * step)] for i in range(count)]
    frames = [nearest_frame(times, max(0.0, t - LEAD_S)) for t in serves]
    return sorted(set(frames))


def to_table(marks: Marks, times: Sequence[float], split: Split) -> pa.Table:
    """The clicks as a `foot_labels` table. Frames with no marks are left out, and a frame
    with fewer than 4 is kept as unfinished. Raises `NothingToSave` when no frame has a mark."""
    seen: set[int] = set()
    rows = []
    for frame in sorted(marks.frames, key=lambda f: f.frame):
        if frame.frame in seen:
            raise ValueError(f"frame {frame.frame} is given twice")
        seen.add(frame.frame)
        if not 0 <= frame.frame < len(times):
            raise ValueError(f"frame {frame.frame} is outside the video's {len(times)} frames")
        rows += [
            FootLabelRow(
                frame=frame.frame, t=times[frame.frame], x=f.x, y=f.y, status=f.status, split=split
            )
            for f in frame.feet
        ]
    if not rows:
        raise NothingToSave("no frame has a mark yet")
    table = FOOT_LABELS.table(rows)
    errors = FOOT_LABELS.errors(table)
    if errors:
        raise ValueError("; ".join(errors))
    return table


def from_table(table: pa.Table) -> Marks:
    """A saved `foot_labels` table as marks, frame by frame in file order."""
    frames: dict[int, list[Foot]] = {}
    for row in FOOT_LABELS.rows(table):
        frames.setdefault(row.frame, []).append(Foot(status=row.status, x=row.x, y=row.y))
    return Marks(frames=[FrameMarks(frame=f, feet=feet) for f, feet in frames.items()])


def session_frames(planned: Sequence[int], saved: Marks) -> list[FrameMarks]:
    """The planned frames with any saved marks, then saved frames the plan no longer has, for
    instance after the rally gold changed."""
    by_frame = {f.frame: f for f in saved.frames}
    frames = [by_frame.pop(f, FrameMarks(frame=f, feet=[])) for f in planned]
    return frames + sorted(by_frame.values(), key=lambda f: f.frame)


def resolve_split(
    catalog: Mapping[str, CatalogRow] | None, video_id: str, given: Split | None
) -> Split:
    """The video's split, which every foot click carries. With a catalog it comes from there,
    and a `given` split must agree. Without one, the split must be given."""
    if catalog is None:
        if given is None:
            raise ValueError(
                "R2 is off, so there is no catalog: pass --split with the video's split"
            )
        return given
    row = catalog.get(video_id)
    if row is None:
        raise ValueError(f"{video_id} isn't in the catalog")
    if given is not None and given != row.split:
        raise ValueError(f"the catalog has {video_id} in {row.split}, not {given}")
    return row.split
