"""The review error and its threshold on synthetic cameras (docs/COURT.md, #165).

No real footage.
"""

import numpy as np
import pytest

from dinkdata.contracts.camera_clicks import CourtLine, FloorKeypoint
from dinkdata.court.floor import court_to_image
from dinkdata.court.review import (
    KEYPOINT_THRESHOLD_PX,
    REVIEW_THRESHOLD_PX,
    review,
    review_threshold_px,
)
from dinkdata.court.solver import HeldBackErrorUndefined, line_centre, solve
from tests.court.clicks import DRAFTED_CORNER as CORNER
from tests.court.clicks import VIDEO, drafted, drafted_truth, make_clicks


def test_exact_clicks_have_no_review_error_and_no_flag():
    clicks = make_clicks(drafted_truth())
    result = review(clicks, solve(clicks, setup="dtl_high").camera)
    assert set(result.held_back_px) == set(clicks.keypoints)
    assert result.error_px < 0.5
    assert result.error_px == pytest.approx(np.mean(list(result.held_back_px.values())))
    assert set(result.keypoint_px) == set(clicks.keypoints)
    assert max(result.keypoint_px.values()) < 0.5
    assert not result.flagged
    assert result.reasons == []


def test_a_corner_moved_with_its_own_line_points_shows_its_full_error():
    """Leave-one-out keeps the moved line points, which predict the moved corner. The review
    error drops them too, so the rest of the court predicts the corner where it truly is."""
    clicks = drafted((3.0, 3.0))
    fit = solve(clicks, setup="dtl_high")
    result = review(clicks, fit.camera)
    assert result.held_back_px[CORNER] == pytest.approx(np.hypot(3.0, 3.0), abs=0.3)
    assert fit.held_back_px[CORNER] < result.held_back_px[CORNER] - 1.0
    assert result.keypoint_px == pytest.approx(fit.held_back_px)


def test_a_calibration_over_the_threshold_is_flagged():
    clicks = drafted((40.0, 40.0))
    result = review(clicks, solve(clicks, setup="dtl_high").camera)
    assert result.threshold_px == REVIEW_THRESHOLD_PX
    assert result.error_px > result.threshold_px
    assert result.flagged
    assert any("review error" in reason for reason in result.reasons)


def test_one_keypoint_far_off_flags_a_calibration_whose_mean_is_under_the_threshold():
    """A keypoint clicked 20 px off, with no line point moved, has a held-back error near 20 px.
    The mean over every keypoint stays under 6 px, so only the keypoint rule flags it."""
    clicks = make_clicks(drafted_truth())
    x, y = clicks.keypoints["far_kitchen_centre"]
    clicks.keypoints["far_kitchen_centre"] = (x + 20.0, y)
    result = review(clicks, solve(clicks, setup="dtl_high").camera)
    assert result.error_px <= result.threshold_px
    assert result.keypoint_px["far_kitchen_centre"] > result.keypoint_threshold_px
    assert result.flagged
    assert result.reasons == [
        f"far_kitchen_centre's held-back error is "
        f"{result.keypoint_px['far_kitchen_centre']:.2f} px, over 11.50 px"
    ]


def test_the_thresholds_are_6_and_11_5_px_at_1080p_and_scale_with_the_height():
    assert REVIEW_THRESHOLD_PX == 6.0
    assert KEYPOINT_THRESHOLD_PX == 11.5
    assert review_threshold_px(1080) == pytest.approx(6.0)
    assert review_threshold_px(720) == pytest.approx(4.0)
    assert review_threshold_px(720, KEYPOINT_THRESHOLD_PX) == pytest.approx(11.5 * 720 / 1080)


def test_a_camera_from_other_clicks_is_refused():
    clicks = make_clicks(drafted_truth())
    camera = solve(clicks, setup="dtl_high").camera
    other = camera.model_copy(update={"version": 2})
    with pytest.raises(ValueError, match="v2"):
        review(clicks, other)


def test_a_refit_left_too_little_to_fit_is_refused():
    """4 keypoints and 2 lines whose clicks all lie within 3 ft of one corner. Refit without
    that corner, the review drops both lines and has 3 keypoints and no line, so its error is
    undefined, as `solve`'s is with too few lines."""
    camera = drafted_truth()
    corners: list[FloorKeypoint] = [
        "far_left_corner",
        "far_right_corner",
        "near_left_corner",
        "near_right_corner",
    ]
    clicks = make_clicks(camera, keypoints=corners, lines=[], net_tops=[])
    near: dict[CourtLine, list[tuple[float, float]]] = {
        "far_baseline": [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)],
        "left_sideline": [(0.0, 0.0), (0.0, 1.0), (0.0, 2.0)],
    }
    for line, points in near.items():
        floor = np.array([line_centre(p) for p in points])
        pixels = court_to_image(camera, floor, video_size=VIDEO)
        clicks.line_points[line] = [(float(x), float(y)) for x, y in pixels]
    fitted = solve(clicks, setup="dtl_high").camera
    with pytest.raises(HeldBackErrorUndefined, match="far_left_corner"):
        review(clicks, fitted)
