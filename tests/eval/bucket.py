"""A synthetic bucket for eval tests, built in a temp folder from the committed examples.

No real footage, ids or labels: every id is a made-up `5eed` id.
"""

import json
from collections.abc import Collection
from pathlib import Path
from typing import Any

from dinkdata.contracts.ball import BALL, BALL_LABELS, BallLabelRow, BallRow
from dinkdata.contracts.catalog import CATALOG, CatalogRow
from dinkdata.contracts.feet import FOOT_LABELS, FootLabelRow
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.named_feet import NAMED_FOOT_LABELS, NamedFootLabelRow
from tests.contracts.examples import example
from tests.eval.event_logs import reviewed
from tests.fixtures.folder_store import FolderStore

RUN = "r_synthetic"
V1, V2, V3 = "v_5eed00000000e101", "v_5eed00000000e102", "v_5eed00000000e103"
V4, V5 = "v_5eed00000000e104", "v_5eed00000000e105"
C1, C2, C3 = "c_5eed00000000c101", "c_5eed00000000c102", "c_5eed00000000c103"


class Bucket:
    def __init__(self, root: Path) -> None:
        self.store = FolderStore(root)
        self.catalog: list[CatalogRow] = []

    def write_json(self, path: str, data: Any) -> None:
        target = self.store.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data))

    def video(self, video_id: str, camera_id: str, setup: str | None, split: str) -> None:
        row = example("catalog")[0] | {
            "video_id": video_id,
            "facility_id": "f_5eed" + video_id[-12:],
            "camera_id": camera_id,
            "setup": setup,
            "split": split,
        }
        self.catalog.append(CatalogRow.model_validate(row))
        path = self.store.root / "catalog/catalog.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        CATALOG.write(CATALOG.table(self.catalog), path)

    def camera(self, camera_id: str, version: int, setup: str, error_px: float) -> None:
        data = example("camera") | {
            "camera_id": camera_id,
            "version": version,
            "setup": setup,
            "reprojection_error_px": error_px,
        }
        self.write_json(f"cameras/{camera_id}/v{version}/camera.json", data)

    def run_events(self, video_id: str, camera: tuple[str, int] | None, run: str = RUN) -> None:
        self.write_json(f"runs/{run}/{video_id}/events.json", events(video_id, camera))

    def gold_events(
        self, video_id: str, labeller: str, version: int, unreviewed: Collection[str] = ()
    ) -> None:
        """The committed example, reviewed except for the rally ids in `unreviewed`."""
        log = reviewed(EventLog.model_validate(events(video_id, None)), but=unreviewed)
        data = log.model_dump(mode="json", by_alias=True)
        self.write_json(f"labels/gold-events/{video_id}/{labeller}/v{version}.json", data)

    def silver(self, video_id: str, version: int = 1) -> None:
        """Robby's silver labels and Claude's draft of them. Both are the committed example
        with its rallies reviewed and their events gone, so they score nothing like the gold."""
        log = reviewed(EventLog.model_validate(events(video_id, None)))
        data = log.model_dump(mode="json", by_alias=True)
        for game in data["games"]:
            for rally in game["rallies"]:
                rally["events"] = []
        for folder in (f"silver-events/{video_id}/robby", f"silver-drafts/{video_id}/claude"):
            self.write_json(f"labels/{folder}/v{version}.json", data)

    def gold_rallies(self, video_id: str, labeller: str, version: int) -> None:
        data = example("rallies") | {"video_id": video_id, "labeller": labeller}
        self.write_json(f"labels/gold-rallies/{video_id}/{labeller}/v{version}.json", data)

    def ball_labels(
        self,
        video_id: str,
        labeller: str,
        version: int,
        split: str,
        rows: list[BallLabelRow] | None = None,
    ) -> None:
        """`rows`, or the committed example's rows with `split`."""
        if rows is None:
            examples = example("ball_labels")
            rows = [BallLabelRow.model_validate(r | {"split": split}) for r in examples]
        path = self.store.root / f"labels/ball/{video_id}/{labeller}/v{version}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        BALL_LABELS.write(BALL_LABELS.table(rows), path)

    def foot_labels(
        self,
        video_id: str,
        labeller: str,
        version: int,
        split: str,
        rows: list[FootLabelRow] | None = None,
    ) -> None:
        """`rows`, or the committed example's rows with `split`."""
        if rows is None:
            examples = example("foot_labels")
            rows = [FootLabelRow.model_validate(r | {"split": split}) for r in examples]
        path = self.store.root / f"labels/feet/{video_id}/{labeller}/v{version}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        FOOT_LABELS.write(FOOT_LABELS.table(rows), path)

    def named_foot_labels(
        self,
        video_id: str,
        labeller: str,
        version: int,
        split: str,
        rows: list[NamedFootLabelRow] | None = None,
    ) -> None:
        """`rows`, or the committed example's rows with `split`."""
        if rows is None:
            examples = example("named_foot_labels")
            rows = [NamedFootLabelRow.model_validate(r | {"split": split}) for r in examples]
        path = self.store.root / f"labels/named_feet/{video_id}/{labeller}/v{version}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        NAMED_FOOT_LABELS.write(NAMED_FOOT_LABELS.table(rows), path)

    def run_ball(self, video_id: str, rows: list[BallRow], run: str = RUN) -> None:
        path = self.store.root / f"runs/{run}/{video_id}/ball.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        BALL.write(BALL.table(rows), path)


def events(video_id: str, camera: tuple[str, int] | None) -> dict:
    data = example("events")
    data["video"]["id"] = video_id
    data["video"]["frames"] = f"videos/{video_id}.frames.parquet"
    data["camera"] = None if camera is None else {"id": camera[0], "version": camera[1]}
    return data
