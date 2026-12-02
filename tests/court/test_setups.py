"""The camera setup suggested from a fitted pose (docs/COURT.md, rule 7). Synthetic cameras."""

import pytest

from dinkdata.court.setups import DIAGONAL_YAW_DEG, HIGH_FT, height_ft, suggest_setup, yaw_deg
from tests.court.cameras import SETUPS, looking_at


@pytest.mark.parametrize("setup", list(SETUPS))
def test_each_synthetic_setup_gets_its_own_suggestion(setup):
    s = SETUPS[setup]
    camera = looking_at(s["x"], s["y"], s["height"], s["target"])
    assert suggest_setup(camera) == setup


def test_height_and_yaw_come_from_the_pose():
    camera = looking_at(26.0, 52.0, 10.0, (10.0, 22.0))
    assert height_ft(camera) == pytest.approx(10.0)
    # Aimed 16 ft across for every 30 ft down the court.
    assert yaw_deg(camera) == pytest.approx(28.07, abs=0.01)
    straight = looking_at(10.0, 54.0, 5.0, (10.0, 20.0))
    assert yaw_deg(straight) == pytest.approx(0.0, abs=1e-6)


def test_yaw_is_the_same_turned_left_or_right():
    left = looking_at(-6.0, 52.0, 10.0, (10.0, 22.0))
    right = looking_at(26.0, 52.0, 10.0, (10.0, 22.0))
    assert yaw_deg(left) == pytest.approx(yaw_deg(right))


def test_a_high_turned_camera_is_diagonal():
    camera = looking_at(26.0, 52.0, 15.0, (10.0, 22.0))
    assert height_ft(camera) > HIGH_FT
    assert suggest_setup(camera) == "diagonal"


@pytest.mark.parametrize(
    ("height", "expected"), [(HIGH_FT - 0.05, "dtl_low"), (HIGH_FT + 0.05, "dtl_high")]
)
def test_height_splits_down_the_line_at_6_56_ft(height, expected):
    camera = looking_at(10.0, 54.0, height, (10.0, 20.0))
    assert suggest_setup(camera) == expected


@pytest.mark.parametrize(("turn", "expected"), [(-0.5, "dtl_high"), (0.5, "diagonal")])
def test_yaw_splits_diagonal_at_20_degrees(turn, expected):
    import math

    angle = math.radians(DIAGONAL_YAW_DEG + turn)
    # From (10, 54), aim 34 ft down the court and tan(angle) * 34 ft across.
    target = (10.0 - 34.0 * math.tan(angle), 20.0)
    camera = looking_at(10.0, 54.0, 15.0, target)
    assert yaw_deg(camera) == pytest.approx(DIAGONAL_YAW_DEG + turn)
    assert suggest_setup(camera) == expected
