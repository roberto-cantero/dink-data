"""The review error and its threshold on synthetic cameras (docs/COURT.md, #165).

No real footage.
"""

import numpy as np
import pytest

from dinkdata.court.review import REVIEW_THRESHOLD_PX, review, review_threshold_px
from dinkdata.court.solver import solve
from tests.court.clicks import DRAFTED_CORNER as CORNER
from tests.court.clicks import drafted, drafted_truth, make_clicks


def truth():
    return drafted_truth()


def test_exact_clicks_have_no_review_error_and_no_flag():
    clicks = make_clicks(truth())
    result = review(clicks, solve(clicks, setup="dtl_high").camera)
    assert set(result.held_back_px) == set(clicks.keypoints)
    assert result.error_px < 0.5
    assert result.error_px == pytest.approx(np.mean(list(result.held_back_px.values())))
    assert not result.flagged


def test_a_corner_moved_with_its_own_line_points_shows_its_full_error():
    """Leave-one-out keeps the moved line points, which predict the moved corner. The review
    error drops them too, so the rest of the court predicts the corner where it truly is."""
    clicks = drafted((3.0, 3.0))
    fit = solve(clicks, setup="dtl_high")
    result = review(clicks, fit.camera)
    assert result.held_back_px[CORNER] == pytest.approx(np.hypot(3.0, 3.0), abs=0.3)
    assert fit.held_back_px[CORNER] < result.held_back_px[CORNER] - 1.0


def test_a_calibration_over_the_threshold_is_flagged():
    clicks = drafted((40.0, 40.0))
    result = review(clicks, solve(clicks, setup="dtl_high").camera)
    assert result.threshold_px == REVIEW_THRESHOLD_PX
    assert result.error_px > result.threshold_px
    assert result.flagged


def test_the_threshold_is_6_px_at_1080p_and_scales_with_the_height():
    assert REVIEW_THRESHOLD_PX == 6.0
    assert review_threshold_px(1080) == pytest.approx(6.0)
    assert review_threshold_px(720) == pytest.approx(4.0)


def test_a_camera_from_other_clicks_is_refused():
    clicks = make_clicks(truth())
    camera = solve(clicks, setup="dtl_high").camera
    other = camera.model_copy(update={"version": 2})
    with pytest.raises(ValueError, match="v2"):
        review(clicks, other)
