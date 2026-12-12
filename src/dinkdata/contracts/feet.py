"""`foot_labels.parquet`: foot clicks, the gold for foot error. Owner: Marti (DESIGN 6.6, 9).

A labeller marks the 4 players on a serve frame. Each player is one row. A `visible` row holds
the click, in full-resolution pixels, on the floor point midway between the player's two feet.
A `hidden` row is a player whose feet another player or the net blocks, and an `out_of_frame`
row is a player whose feet are outside the picture. Neither has a click, and nobody guesses.

Rows carry no player id. Eval pairs gold and run foot points in each frame by distance, so foot
error stays separate from identity. A frame has up to 4 rows. One with fewer is unfinished, and
eval leaves it out. Court feet aren't stored: eval maps the pixels to the floor with the run's
calibration, so recalibrating a camera never makes the labels stale. Every row carries the
video's split, so a table never mixes training and test labels.
"""

from typing import Literal

import numpy as np
import pyarrow as pa
from pydantic import Field, model_validator

from dinkdata.contracts.common import Frame, Seconds, Split, StrictModel
from dinkdata.contracts.tables import TableContract, column, is_null

SCHEMA_NAME = "dinkdata.foot_labels/v1"
PLAYERS_PER_FRAME = 4
SPLITS = ("train", "dev", "test")

FootStatus = Literal["visible", "hidden", "out_of_frame"]
STATUSES: tuple[str, ...] = ("visible", "hidden", "out_of_frame")

FOOT_LABELS_SCHEMA = pa.schema(
    [
        pa.field("frame", pa.int64(), nullable=False),
        pa.field("t", pa.float64(), nullable=False),
        pa.field("x", pa.float32()),
        pa.field("y", pa.float32()),
        pa.field("status", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
    ],
    metadata={"schema": SCHEMA_NAME},
)


class FootLabelRow(StrictModel):
    """One player on one frame of foot_labels.parquet."""

    frame: Frame
    t: Seconds
    x: float | None = Field(
        allow_inf_nan=False,
        description="Pixels at full resolution, the floor point midway between the feet. "
        "null unless status is visible.",
    )
    y: float | None = Field(
        allow_inf_nan=False, description="Pixels at full resolution. null unless status is visible."
    )
    status: FootStatus = Field(
        description="visible: clicked. hidden: blocked by another player or the net. "
        "out_of_frame: the feet are outside the picture. Only visible rows have a click."
    )
    split: Split

    @model_validator(mode="after")
    def _row_rules(self) -> "FootLabelRow":
        if (self.x is None) != (self.y is None):
            raise ValueError("x and y must both be set or both null")
        if (self.x is not None) != (self.status == "visible"):
            raise ValueError("x and y are set exactly when status is visible")
        return self


def foot_rules(table: pa.Table) -> list[str]:
    """The whole-table rules, shared with named foot clicks (`named_feet`)."""
    errors: list[str] = []
    frame, t = column(table, "frame"), column(table, "t")
    if np.any((frame < 0) | ~np.isfinite(t) | (t < 0)):
        errors.append("frame and t must be non-negative")
    else:
        d_frame, d_t = np.diff(frame), np.diff(t)
        if np.any(d_frame < 0):
            errors.append("rows must be sorted by frame")
        elif np.any(((d_frame == 0) & (d_t != 0)) | ((d_frame > 0) & (d_t <= 0))):
            errors.append("t must be the same within a frame and rise with frame")
        _, counts = np.unique(frame, return_counts=True)
        if np.any(counts > PLAYERS_PER_FRAME):
            errors.append(f"at most {PLAYERS_PER_FRAME} rows per frame, one per player")
    status = np.asarray(table.column("status").to_pylist(), dtype=object)
    if not set(status) <= set(STATUSES):
        errors.append(f"status must be one of {', '.join(STATUSES)}")
    x_null, y_null = is_null(table, "x"), is_null(table, "y")
    if np.any(x_null != y_null):
        errors.append("x and y must both be set or both null")
    elif np.any(x_null == (status == "visible")):
        errors.append("x and y are set exactly when status is visible")
    splits = set(table.column("split").to_pylist())
    if len(splits) != 1 or not splits <= set(SPLITS):
        errors.append(f"split must be one of {', '.join(SPLITS)}, the same on every row")
    return errors


FOOT_LABELS = TableContract(FOOT_LABELS_SCHEMA, FootLabelRow, foot_rules)
