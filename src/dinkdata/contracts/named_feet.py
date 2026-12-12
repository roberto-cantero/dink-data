"""`named_foot_labels.parquet`: named foot clicks, the gold for the reel marker. Owner: Marti
(DESIGN 6.12, 9).

A labeller marks the 4 players on a frame during a rally, as in foot clicks, and names each one
p1 to p4 by the GLOSSARY convention. Each player is one row with its `player_id`. A `visible`
row holds the click, in full-resolution pixels, on the floor point midway between the player's
feet. A `hidden` or `out_of_frame` row has no click, and nobody guesses.

The file names no run and no clip, so any run can be scored on it and it never goes stale. A
frame has at most one row per player and is finished when all four are present. Eval leaves an
unfinished frame out. Court feet aren't stored: eval maps the pixels to the floor with the run's
calibration. Every row carries the video's split.
"""

import numpy as np
import pyarrow as pa
from pydantic import Field

from dinkdata.contracts.common import PlayerId
from dinkdata.contracts.feet import FootLabelRow, foot_rules
from dinkdata.contracts.tables import TableContract, column

SCHEMA_NAME = "dinkdata.named_foot_labels/v1"
PLAYER_IDS = ("p1", "p2", "p3", "p4")

NAMED_FOOT_LABELS_SCHEMA = pa.schema(
    [
        pa.field("frame", pa.int64(), nullable=False),
        pa.field("t", pa.float64(), nullable=False),
        pa.field("player_id", pa.string(), nullable=False),
        pa.field("x", pa.float32()),
        pa.field("y", pa.float32()),
        pa.field("status", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
    ],
    metadata={"schema": SCHEMA_NAME},
)


class NamedFootLabelRow(FootLabelRow):
    """One named player on one frame of named_foot_labels.parquet."""

    player_id: PlayerId = Field(description="p1 to p4, by the GLOSSARY convention.")


def _rules(table: pa.Table) -> list[str]:
    errors = foot_rules(table)
    ids = np.asarray(table.column("player_id").to_pylist(), dtype=object)
    if not set(ids) <= set(PLAYER_IDS):
        errors.append(f"player_id must be one of {', '.join(PLAYER_IDS)}")
    pairs = set(zip(column(table, "frame").tolist(), ids.tolist(), strict=True))
    if len(pairs) != len(table):
        errors.append("each player appears at most once per frame")
    return errors


NAMED_FOOT_LABELS = TableContract(NAMED_FOOT_LABELS_SCHEMA, NamedFootLabelRow, _rules)
