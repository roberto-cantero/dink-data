"""The players stage's per-frame work: people, feet on the court, tracks and colours."""

import numpy as np
import pytest

from dinkdata.contracts.players import players_errors
from dinkdata.players.extract import SINGLE_TRACKS, extract, players_table, sample_frames
from dinkdata.players.models import Detections
from dinkdata.video.reader import VideoFrame

HEIGHT, WIDTH = 100, 200


def keypoints_for(box: np.ndarray) -> np.ndarray:
    """17 keypoints with both ankles found at the box's bottom corners."""
    k = np.zeros((17, 3), dtype=np.float32)
    x1, y1, x2, y2 = box
    k[:, 0], k[:, 1], k[:, 2] = (x1 + x2) / 2, (y1 + y2) / 2, 0.9
    k[15], k[16] = (x1 + 2, y2, 0.9), (x2 - 2, y2, 0.9)
    return k


class FakeDetector:
    """The same boxes in every frame: two players and a spectator far off the court."""

    boxes = np.array([[10, 20, 30, 60], [100, 30, 120, 70], [180, 10, 195, 50]], dtype=np.float32)

    def __call__(self, image: np.ndarray, region=None) -> Detections:
        return Detections(self.boxes.copy(), np.array([0.9, 0.8, 0.7], dtype=np.float32))


class FakePose:
    calls: list[int] = []

    def __call__(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        self.calls.append(len(boxes))
        return np.stack([keypoints_for(b) for b in boxes]) if len(boxes) else np.zeros((0, 17, 3))


def to_court(pixels: np.ndarray) -> np.ndarray:
    """A pretend floor mapping: a tenth of a foot per pixel, so x 180 px is 18 ft... except the
    spectator's column, which maps far behind the baseline."""
    feet = np.asarray(pixels, dtype=float) / 5.0
    feet[np.asarray(pixels)[:, 0] > 170, 1] = 90.0
    return feet


def frames(n: int) -> list[VideoFrame]:
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    image[:, :60] = (200, 30, 30)
    return [VideoFrame(index=i * 3, t=i * 0.1, image=image) for i in range(n)]


def test_sample_frames_keeps_frames_at_least_a_step_apart_by_their_timestamps():
    times = np.array([0.0, 0.033, 0.066, 0.1, 0.2, 0.25, 0.3, 0.31])
    assert sample_frames(times, 0.0, 0.31, step=0.1) == [0, 3, 4, 6]


def test_people_off_the_court_are_dropped_before_pose_and_tracking():
    pose = FakePose()
    pose.calls = []
    found = extract(frames(3), FakeDetector(), pose, to_court)
    assert pose.calls == [2, 2, 2]
    assert len(found.tracked.frame) == 6
    assert list(found.tracked.frame) == [0, 0, 3, 3, 6, 6]


def test_feet_are_mapped_from_the_ankle_midpoint():
    found = extract(frames(1), FakeDetector(), FakePose(), to_court)
    assert found.tracked.feet[0] == pytest.approx([20 / 5, 60 / 5])
    assert not found.estimated.any()


def test_each_person_keeps_one_track_and_a_colour_feature():
    found = extract(frames(4), FakeDetector(), FakePose(), to_court)
    tracks = found.tracked.track.reshape(4, 2)
    assert (tracks == tracks[0]).all()
    assert tracks[0, 0] != tracks[0, 1]
    assert found.tracked.colour.shape[0] == 8
    assert np.linalg.norm(found.tracked.colour, axis=1) == pytest.approx(1.0)


def test_players_table_meets_the_contract_with_the_ids_given():
    found = extract(frames(2), FakeDetector(), FakePose(), to_court)
    table = players_table(found, ["p1", None, "p1", "p3"])
    assert players_errors(table) == []
    assert table.column("player_id").to_pylist() == ["p1", None, "p1", "p3"]
    assert table.column("team").to_pylist() == ["A", None, "A", "B"]
    assert table.column("foot_court").to_pylist()[0] == pytest.approx([4.0, 12.0])


def test_a_sighting_outside_every_track_gets_its_own_track_id():
    """ByteTrack confirms a new track only on its second sighting, so a person who appears
    after the first frame has no track in the frame they appear."""

    class Late(FakeDetector):
        n = 0

        def __call__(self, image, region=None):
            self.n += 1
            k = 1 if self.n == 1 else 2
            return Detections(self.boxes[:k].copy(), np.full(k, 0.9, dtype=np.float32))

    found = extract(frames(2), Late(), FakePose(), to_court)
    first, kept, late = found.tracked.track
    assert first == kept < SINGLE_TRACKS
    assert late >= SINGLE_TRACKS
    assert players_errors(players_table(found, [None] * 3)) == []
