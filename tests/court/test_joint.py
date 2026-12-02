"""The joint fit for a lens group on synthetic cameras (ADR 0020). No real footage.

Each joint fit refits the whole group once per keypoint for the held-back error, so these
tests use the minimum clicks a camera may have: 4 far keypoints and points on 3 lines. The two
seed sweeps share their cameras' single fits, which a joint fit starts from.
"""

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dinkdata.contracts.camera import CameraCalibration, ImageSize
from dinkdata.contracts.camera_clicks import CameraClicks
from dinkdata.contracts.common import CameraSetup
from dinkdata.court.joint import (
    CONSISTENT_SIGMAS,
    JointCamera,
    JointFit,
    LensCorrection,
    solve_joint,
)
from dinkdata.court.solver import TooFewKeypoints, solve
from tests.court.cameras import BARREL, looking_at
from tests.court.clicks import make_clicks
from tests.court.test_solver import (
    FOUR,
    MINIMUM_LINES,
    SOLVER_SETUPS,
    STRONGER_BARREL,
    centre_of,
)

SEEDS = range(10)
NOISE_PX = 1.0

GROUP = [looking_at(**SOLVER_SETUPS[s], **STRONGER_BARREL) for s in SOLVER_SETUPS]
"""Three partial-court cameras, low and high down the line and diagonal, with one lens."""

ODD_ONE = looking_at(x=-6.0, y=52.0, height=10.0, target=(10.0, 22.0), setup="diagonal", **BARREL)
"""A diagonal camera from the other side, with a weaker lens than the group's."""

CAMERAS = [*GROUP, ODD_ONE]


@dataclass(frozen=True)
class Seed:
    """Each camera's clicks for one seed, and its single fit, as ADR 0020 makes first."""

    clicks: list[tuple[CameraClicks, CameraSetup]]
    singles: list[CameraCalibration]

    def pick(self, *indices: int) -> dict[str, Any]:
        """`solve_joint`'s arguments for the cameras at these indices of CAMERAS."""
        return {
            "cameras": [self.clicks[n] for n in indices],
            "singles": [self.singles[n] for n in indices],
        }


def camera_clicks(n: int, seed: int) -> tuple[CameraClicks, CameraSetup]:
    """The minimum clicks on CAMERAS[n], with its own camera id and noise."""
    truth = CAMERAS[n]
    clicks = make_clicks(
        truth, noise_px=NOISE_PX, seed=100 * seed + n, keypoints=FOUR, lines=MINIMUM_LINES
    )
    return clicks.model_copy(update={"camera_id": f"c_5eed00000000{n:04x}"}), truth.setup


def make_seed(seed: int) -> Seed:
    clicks = [camera_clicks(n, seed) for n in range(len(CAMERAS))]
    return Seed(clicks=clicks, singles=[solve(c, setup=setup).camera for c, setup in clicks])


@pytest.fixture(scope="module")
def seeds() -> list[Seed]:
    """Every seed's single fits, made once for both sweeps, which share cameras."""
    return [make_seed(seed) for seed in SEEDS]


@pytest.fixture(scope="module")
def seed_zero() -> Seed:
    """The first seed alone, for tests that need one, so they don't wait for every seed."""
    return make_seed(0)


def errors(camera: CameraCalibration, truth: CameraCalibration) -> np.ndarray:
    """The focal length's relative error, k1's error and the camera centre's error in feet."""
    return np.array(
        [
            abs(camera.intrinsics.fx / truth.intrinsics.fx - 1),
            abs(camera.distortion.k1 - truth.distortion.k1),
            float(np.linalg.norm(centre_of(camera) - centre_of(truth))),
        ]
    )


def test_a_shared_lens_is_recovered_better_jointly_than_by_single_fits(seeds: list[Seed]):
    """Each partial court leaves the lens loose. Fitting 3 together pins it down."""
    single_errors, joint_errors = [], []
    for seed, made in zip(SEEDS, seeds, strict=True):
        args = made.pick(0, 1, 2)

        joint = solve_joint(**args)

        assert joint.consistent, f"seed {seed}"
        single = np.mean([errors(c, t) for c, t in zip(args["singles"], GROUP, strict=True)], 0)
        fitted = [c.fit.camera for c in joint.cameras]
        together = np.mean([errors(c, t) for c, t in zip(fitted, GROUP, strict=True)], axis=0)
        # k1 is what a partial court fixes worst, and the joint fit fixes it on every seed.
        assert together[1] < single[1], f"seed {seed}"
        single_errors.append(single)
        joint_errors.append(together)

        for (clicks, setup), camera in zip(args["cameras"], joint.cameras, strict=True):
            fit = camera.fit
            assert (fit.camera.camera_id, fit.camera.setup) == (clicks.camera_id, setup)
            assert set(fit.held_back_px) == set(clicks.keypoints)
            assert fit.camera.reprojection_error_px == pytest.approx(
                np.mean(list(fit.held_back_px.values()))
            )
            assert fit.camera.reprojection_error_px < 4 * NOISE_PX
            # Each output is a valid camera.json v1.
            saved = fit.camera.model_dump_json(by_alias=True)
            assert CameraCalibration.model_validate_json(saved) == fit.camera
            assert fit.camera.intrinsics.fx == pytest.approx(
                joint.focal * fit.camera.image_size.height * np.exp(camera.correction.log_focal)
            )

    single_mean, joint_mean = np.mean(single_errors, axis=0), np.mean(joint_errors, axis=0)
    # Over the seeds, the focal length, k1 and the camera centres are all closer to the truth.
    assert (joint_mean < single_mean).all(), (single_mean, joint_mean)
    assert joint_mean[1] < single_mean[1] / 2


@pytest.mark.parametrize(
    "pair", [(0, 1), (0, 2), (1, 2)], ids=["low+high", "low+diag", "high+diag"]
)
def test_a_camera_whose_lens_differs_makes_the_group_inconsistent(
    seeds: list[Seed], pair: tuple[int, int]
):
    """Any two cameras that share a lens, with the odd one, on every seed.

    The odd camera's correction passes one sigma, but it isn't always the largest. With the
    low down-the-line camera in the group, the odd lens pulls the shared lens far enough that
    a matching camera's correction is as large. So the verdict is the group's.
    """
    for seed, made in zip(SEEDS, seeds, strict=True):
        joint = solve_joint(**made.pick(*pair, len(CAMERAS) - 1))

        sizes = [camera.correction.sigmas for camera in joint.cameras]
        assert not joint.consistent, f"seed {seed}: {sizes}"
        assert sizes[-1] > CONSISTENT_SIGMAS, f"seed {seed}: {sizes}"


def test_a_group_is_consistent_while_every_correction_is_under_the_limit():
    def group(*sizes: float) -> JointFit:
        cameras = [
            JointCamera(fit=None, correction=LensCorrection(log_focal=0.0, k1=0.02 * s, k2=0.0))  # pyright: ignore[reportArgumentType]
            for s in sizes
        ]
        return JointFit(focal=1.0, k1=0.0, k2=0.0, cameras=cameras)

    assert group(0.2, 0.9).consistent
    assert not group(0.2, 1.1).consistent


def test_without_single_fits_it_fits_each_camera_alone_first(seed_zero: Seed):
    args = seed_zero.pick(1, 2)
    given = solve_joint(**args)
    alone = solve_joint(args["cameras"])
    for a, b in zip(given.cameras, alone.cameras, strict=True):
        assert a.fit.camera.intrinsics.fx == pytest.approx(b.fit.camera.intrinsics.fx, rel=1e-3)
        np.testing.assert_allclose(a.fit.camera.translation, b.fit.camera.translation, atol=1e-2)
        assert a.fit.held_back_px == pytest.approx(b.fit.held_back_px, abs=0.01)


def test_single_fits_must_match_the_cameras(seed_zero: Seed):
    args = seed_zero.pick(1, 2)
    with pytest.raises(ValueError, match="single fits are for"):
        solve_joint(args["cameras"], singles=args["singles"][::-1])
    half = args["singles"][1].model_copy(update={"image_size": ImageSize(width=960, height=540)})
    with pytest.raises(ValueError, match="clicks' image size"):
        solve_joint(args["cameras"], singles=[args["singles"][0], half])


def test_a_lens_group_shares_one_image_size():
    first, (clicks, setup) = camera_clicks(1, seed=0), camera_clicks(2, seed=0)
    smaller = clicks.model_copy(update={"image_size": ImageSize(width=1280, height=720)})
    with pytest.raises(ValueError, match="one image size"):
        solve_joint([first, (smaller, setup)])


def test_a_correction_measures_its_size_in_prior_sigmas():
    assert LensCorrection(log_focal=0.0, k1=0.0, k2=0.0).sigmas == 0.0
    assert LensCorrection(log_focal=0.06, k1=0.0, k2=0.08).sigmas == pytest.approx(5.0)


def test_a_refusal_names_the_camera():
    cameras = [camera_clicks(n, seed=0) for n in (0, 1)]
    clicks, setup = cameras[1]
    short = clicks.model_copy(
        update={"keypoints": {k: v for k, v in clicks.keypoints.items() if k != FOUR[0]}}
    )
    with pytest.raises(TooFewKeypoints, match=f"camera {clicks.camera_id}: .*3 floor keypoints"):
        solve_joint([cameras[0], (short, setup)])


def test_a_joint_fit_needs_two_different_cameras():
    cameras = [camera_clicks(n, seed=0) for n in (0, 1)]
    with pytest.raises(ValueError, match="at least 2"):
        solve_joint(cameras[:1])
    with pytest.raises(ValueError, match="each camera once"):
        solve_joint([cameras[0], cameras[0]])


def test_importing_the_joint_fit_does_not_import_scipy():
    script = (
        "import sys\n"
        "import dinkdata.court.joint\n"
        "assert 'scipy' not in sys.modules, 'scipy was imported'\n"
    )
    root = Path(__file__).parents[2]
    out = subprocess.run(
        [sys.executable, "-c", script], cwd=root, capture_output=True, text=True, check=False
    )
    assert out.returncode == 0, out.stderr
