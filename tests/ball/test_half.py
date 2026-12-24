"""Half of the train clips, to learn whether more labels would help (#203, decision 5)."""

from collections import Counter
from pathlib import Path

import pytest

from dinkdata.ball.clips import ClipError, half_labels, train_labels
from dinkdata.contracts.ball import BALL_LABELS, BallLabelRow
from dinkdata.contracts.catalog import CATALOG, CatalogRow
from dinkdata.contracts.common import CameraSetup

CLIPS: dict[CameraSetup | None, list[int]] = {
    "dtl_low": [1, 1, 1, 1, 1, 1, 1, 2, 2],
    "dtl_high": [1, 1, 1, 1, 2],
    "diagonal": [1, 1, 1, 1],
}
"""The clips of each train video, by camera setup: 11, 6 and 4, so 21 in all."""


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
    return bucket(tmp_path_factory.mktemp("bucket"), CLIPS)


def bucket(root: Path, videos: dict[CameraSetup | None, list[int]]) -> Path:
    """A catalog and label files, with no videos: picking the half must not need them."""
    catalog = []
    for setup, counts in videos.items():
        for clips in counts:
            name = f"5eed{len(catalog):012x}"
            catalog.append(
                CatalogRow(
                    video_id=f"v_{name}", facility_id=f"f_{name}", camera_id=f"c_{name}",
                    uploaded_at=None, duration_s=60.0, fps_nominal=30.0, size_bytes=1000,
                    setup=setup, split="train", fetched=True, notes=None,
                )
            )  # fmt: skip
            rows = [
                BallLabelRow(
                    frame=frame, t=frame / 10, x=None, y=None, visible=False, clicked=False,
                    split="train",
                )
                for clip in range(clips)
                for frame in range(100 * clip, 100 * clip + 3)
            ]  # fmt: skip
            path = root / "labels" / "ball" / f"v_{name}" / "robby" / "v1.parquet"
            path.parent.mkdir(parents=True)
            BALL_LABELS.write(BALL_LABELS.table(rows), path)
    (root / "catalog").mkdir()
    CATALOG.write(CATALOG.table(catalog), root / "catalog" / "catalog.parquet")
    return root


def clips_by_setup(folder: Path, files) -> Counter:
    setup = {
        r.video_id: r.setup for r in CATALOG.rows(CATALOG.read(folder / "catalog/catalog.parquet"))
    }
    found = Counter()
    for file in files:
        frames = BALL_LABELS.read(folder / file.path).num_rows
        found[setup[file.video_id]] += frames // 3
    return found


@pytest.mark.parametrize("seed", range(10))
def test_the_half_has_half_of_each_camera_setups_clips(folder, seed):
    half = half_labels(folder, train_labels(folder), seed)
    found = clips_by_setup(folder, half)
    assert found["dtl_low"] == 5
    assert found["dtl_high"] == 3
    assert found["diagonal"] == 2
    assert sum(found.values()) == 10


def test_a_seed_always_picks_the_same_half_and_another_seed_another_one(folder):
    files = train_labels(folder)
    picks = [half_labels(folder, files, seed) for seed in (0, 0, 1)]
    assert picks[0] == picks[1] == half_labels(folder, files[::-1], 0)
    assert picks[0] != picks[2]


@pytest.mark.parametrize("seed", range(3))
def test_the_next_setup_makes_up_for_one_that_cannot_give_its_half(tmp_path, seed):
    """The only diagonal video has 3 clips, more than half of them, so it stays out."""
    root = bucket(tmp_path, {"diagonal": [3], "dtl_high": [1] * 5})
    found = clips_by_setup(root, half_labels(root, train_labels(root), seed))
    assert found == {"dtl_high": 4}


def test_a_video_whose_camera_has_no_setup_stops_the_half(tmp_path):
    root = bucket(tmp_path, {"dtl_high": [1, 1], None: [1]})
    with pytest.raises(ClipError, match="v_5eed000000000002 has no camera setup"):
        half_labels(root, train_labels(root), 0)
