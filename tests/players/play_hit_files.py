"""The hits of the made-up silver games of the `bucket` fixture, as `dink events hits` leaves
them."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dinkdata.contracts.candidates import CANDIDATES, CandidateRow
from tests.events.silver import RUN_ID, four_player_game, video_id

CLIPS = {video_id(0): [], video_id(1): []}


def write_hits(folder: Path, n: int, *, taught: int, run: str = RUN_ID) -> None:
    """The files a spotter that learned from game `taught` leaves for game `n`."""
    to = folder / video_id(n)
    to.mkdir(parents=True)
    ball = four_player_game(n).ball.select(["frame", "t"])
    pq.write_table(
        ball.append_column("p_hit", pa.array(np.full(len(ball), 0.2))), to / "hits.parquet"
    )
    row = CandidateRow(
        frame=30, t=ball["t"][30].as_py(), conf=0.9, p_hit=0.9, p_bounce=0, p_net=0,
        hitter=(0.97, 0.01, 0.01, 0.01),
    )  # fmt: skip
    CANDIDATES.write(CANDIDATES.table([row]), to / "candidates.parquet")
    learned = [{"video_id": video_id(taught), "camera": f"c_{taught:016x} v1"}]
    record = {"config": {"run": run}, "games": learned}
    (to / "training.json").write_text(json.dumps(record))
