"""`frame_inputs`: what the trained spotter sees of a frame. Every rally is made up."""

import numpy as np
import pyarrow as pa
import pytest

from dinkdata.contracts.tables import column
from dinkdata.events.inputs import HITTER_NAMES, INPUT_NAMES, FrameInputs, frame_inputs
from dinkdata.events.view import CourtView
from dinkdata.events.wrists import PLAYER_IDS, Wrists
from tests.events.rallies import SERVE_RETURN_THIRD_NET, Played, play


@pytest.fixture(scope="module")
def played() -> Played:
    return play(SERVE_RETURN_THIRD_NET, seconds=4.0)


def inputs(played: Played, *, scale: int = 1) -> FrameInputs:
    """The inputs of `played` as a video `scale` times as large shows it."""
    camera = played.cam
    size, lens = camera.image_size, camera.intrinsics
    camera = camera.model_copy(
        update={
            "image_size": size.model_copy(
                update={"width": size.width * scale, "height": size.height * scale}
            ),
            "intrinsics": lens.model_copy(
                update={k: getattr(lens, k) * scale for k in ("fx", "fy", "cx", "cy")}
            ),
        }
    )
    ball, players = played.ball, played.players
    for name in ("x", "y"):
        ball = changed(ball, name, column(ball, name) * scale)
    boxes = players.column("box").combine_chunks().flatten().to_numpy()
    players = changed(players, "box", (boxes * scale).reshape(-1, 4))
    points = players.column("keypoints").combine_chunks().flatten().flatten().to_numpy()
    players = changed(players, "keypoints", points.reshape(-1, 17, 3) * np.array([scale, scale, 1]))
    view = CourtView(camera, (camera.image_size.width, camera.image_size.height))
    return frame_inputs(ball, view, Wrists(players))


def changed(table: pa.Table, name: str, values: np.ndarray) -> pa.Table:
    at = table.schema.get_field_index(name)
    field = table.schema.field(at)
    rows = values if values.ndim == 1 else values.tolist()
    # from_pandas reads NaN as null, as a ball that isn't visible has no x and y.
    return table.set_column(at, field, pa.array(rows, type=field.type, from_pandas=True))


def named(found: FrameInputs, name: str) -> np.ndarray:
    return found.values[:, INPUT_NAMES.index(name)]


def test_the_size_of_the_video_changes_no_input(played):
    """Lengths are in ball widths and feet, never in pixels."""
    small, large = inputs(played), inputs(played, scale=2)

    np.testing.assert_allclose(large.values, small.values, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(large.hitter, small.hitter, rtol=1e-3, atol=1e-3)


def test_a_bounce_is_on_its_side_of_the_net_and_at_its_place(played):
    found = inputs(played)

    for frame, (x, y) in played.truth.bounces:
        assert named(found, "floor_from_net_ft")[frame] == pytest.approx(y - 22, abs=1.0)
        assert named(found, "floor_from_sideline_ft")[frame] == pytest.approx(
            min(x, 20 - x), abs=0.5
        )


def test_a_ball_is_at_the_net_only_in_the_picture_of_the_net_and_only_with_a_camera(played):
    found = inputs(played)
    at_net = named(found, "at_net")
    size = (played.cam.image_size.width, played.cam.image_size.height)
    stopped = played.truth.net
    assert stopped is not None
    last_seen = max(np.flatnonzero(np.isfinite(found.xy[: stopped + 1]).all(axis=1)))
    pixel = found.xy[last_seen]

    assert at_net[last_seen] == 1
    assert all(at_net[frame] == 0 for frame, _ in played.truth.bounces)
    assert CourtView(played.cam, size).at_net(pixel).tolist() == [True]
    assert CourtView(None, size).at_net(pixel).tolist() == [False]


def test_the_track_group_tells_seen_from_filled_and_lost(played):
    """The ball is seen up to frame 60, filled in at 61 and 62, then lost for 3 frames."""
    times = column(played.ball, "t")
    visible, filled = np.ones(len(times), bool), np.zeros(len(times), bool)
    visible[63:66] = False
    filled[61:63] = True
    place = np.where(visible, 500.0, np.nan)
    ball = played.ball
    for name, values in (("visible", visible), ("interpolated", filled), ("x", place)):
        ball = changed(ball, name, values)
    ball = changed(ball, "y", place)
    ball = changed(ball, "conf", np.where(visible, 0.75, 0.25))
    size = (played.cam.image_size.width, played.cam.image_size.height)

    found = frame_inputs(ball, CourtView(played.cam, size), None)

    assert named(found, "filled")[59:67].tolist() == [0, 0, 1, 1, 0, 0, 0, 0]
    assert named(found, "lost")[59:67].tolist() == [0, 0, 0, 0, 1, 1, 1, 0]
    assert named(found, "seen_before_s")[64] == pytest.approx(times[64] - times[60])
    assert named(found, "seen_after_s")[64] == pytest.approx(times[66] - times[64])
    assert named(found, "seen_before_s")[60] == named(found, "seen_after_s")[60] == 0
    np.testing.assert_equal(named(found, "conf_ball")[62:64], [0.75, np.nan])
    np.testing.assert_equal(named(found, "conf_ball+1")[61:63], [0.75, np.nan])
    np.testing.assert_equal(named(found, "conf_lost")[62:64], [np.nan, 0.25])


def test_a_hitters_wrist_is_nearest_the_ball_and_moves_faster_than_the_others(played):
    found = inputs(played)
    frame, player = played.truth.hits[1]

    away = found.hitter[frame, :, HITTER_NAMES.index("wrist_ft")]
    speeds = found.hitter[frame - 5 : frame + 6, :, HITTER_NAMES.index("wrist_ft_s")]
    speed = speeds.max(axis=0)

    n = PLAYER_IDS.index(player)
    assert away[n] < np.delete(away, n).min()
    assert np.delete(speed, n).max() < 1 < speed[n]
    assert named(found, "wrist_ft_1")[frame] == away[n]
    assert named(found, "wrist_ft_s_1")[frame] == speeds[5, n]
