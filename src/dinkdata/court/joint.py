"""The joint fit for a lens group (docs/COURT.md, DESIGN 6.3, ADR 0020).

One partial court can't pin down a lens. `solve_joint` fits several cameras' clicks together.
They share one focal length, k1 and k2. Each camera adds a small correction to those three,
held near zero by a tight prior, and its own pose and net top heights. It returns one
`camera.json` v1 per camera, each with its own held-back error, and refuses a camera on the
same grounds as `solver.solve`.

Nothing here decides which cameras share a lens. #50 picks the lens groups from real residuals.
A camera whose lens differs from the group's shows it: the fit gives it a large correction, a
large held-back error, or both.

The residuals are the single-camera solver's, so every rule there holds here. Each camera's
click residuals, the fold barrier included, use its own lens: the shared lens plus its
correction. The weak lens priors apply once, to the shared lens. A group's cameras share one
image size, so the shared lens and the robust loss scale mean the same for each of them.

The held-back error is leave-one-out, as in `solve`. Each of a camera's floor keypoints is
left out of the whole joint fit, the group is refit, and the camera misses the keypoint by
that much. The shared lens is refit too, so it never saw the keypoint it is measured on.
Holding the other cameras' poses would halve the cost, but it moves a held-back error by up
to 0.15 px on synthetic cameras, so every camera is refit.

The fit builds its Jacobian by forward differences, one camera at a time, so a change to one
camera's parameters evaluates only that camera's clicks. A camera's lens is the shared lens
plus its correction, so the shared lens's columns for its clicks equal its correction's.

Every constant here is provisional, and #50 tunes them on real cameras. scipy is imported
inside the functions, so this module imports without the `cv` extra.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TypeVar

import numpy as np

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.camera_clicks import CameraClicks, FloorKeypoint
from dinkdata.contracts.common import CameraSetup
from dinkdata.court.solver import (
    MAX_EVALUATIONS,
    PLAIN_MAX_EVALUATIONS,
    PRIOR_PX,
    ROBUST_SCALE,
    CalibrationError,
    CalibrationFit,
    FitDidNotConverge,
    _best_fit,
    _calibration,
    _check_camera,
    _Problem,
    _project,
    setup_warnings,
    visible_region,
)

CORRECTION_LOG_FOCAL_SIGMA = 0.02
"""One sigma of a camera's focal length correction, as a natural log ratio. Provisional."""
CORRECTION_K1_SIGMA = 0.02
"""One sigma of a camera's k1 correction. Provisional."""
CORRECTION_K2_SIGMA = 0.02
"""One sigma of a camera's k2 correction. Provisional."""
CONSISTENT_SIGMAS = 1.0
"""The largest correction, in sigmas, a group may show and still be consistent. Provisional.

On synthetic groups the largest correction is 0.13 to 0.62 sigmas when every camera shares
the lens, and 1.53 to 4.22 when one camera's lens differs. #50 sets it from real groups.
"""

T = TypeVar("T")

_LENS = slice(6, 9)
"""Where log(f / image height), k1 and k2 sit in a single camera's parameters."""
_STEP = float(np.sqrt(np.finfo(float).eps))
"""The forward difference step, relative to each parameter's size, as scipy's "2-point"."""


@dataclass(frozen=True)
class LensCorrection:
    """How far one camera's lens sits from the group's shared lens."""

    log_focal: float
    """The natural log of the camera's focal length over the shared one."""
    k1: float
    k2: float

    @property
    def sigmas(self) -> float:
        """The correction's size in prior sigmas: the root sum of squares of its 3 parts."""
        return float(
            np.hypot.reduce(
                [
                    self.log_focal / CORRECTION_LOG_FOCAL_SIGMA,
                    self.k1 / CORRECTION_K1_SIGMA,
                    self.k2 / CORRECTION_K2_SIGMA,
                ]
            )
        )


@dataclass(frozen=True)
class JointCamera:
    """One camera of a joint fit: its calibration and its lens correction."""

    fit: CalibrationFit
    correction: LensCorrection


@dataclass(frozen=True)
class JointFit:
    """A lens group's joint fit. `cameras` is in the order the clicks were given."""

    focal: float
    """The shared focal length, in image heights."""
    k1: float
    k2: float
    cameras: list[JointCamera]

    @property
    def consistent(self) -> bool:
        """Whether every camera's correction is under CONSISTENT_SIGMAS.

        When it is false, one camera's lens likely differs, and the group's outputs should not
        replace the single fits. The largest correction doesn't reliably name that camera: an
        odd lens can pull the shared lens far enough that a matching camera shows a correction
        as large, with a held-back error no worse than alone. To find the odd camera, refit
        the group leaving out each camera in turn (#50).
        """
        return all(camera.correction.sigmas < CONSISTENT_SIGMAS for camera in self.cameras)


def solve_joint(
    cameras: Sequence[tuple[CameraClicks, CameraSetup]],
    *,
    singles: Sequence[CameraCalibration] | None = None,
) -> JointFit:
    """Fit a lens group's cameras together, or raise a `CalibrationError` that names the camera.

    Each item is one camera's clicks and the setup the person picked. Each camera needs the
    clicks `solve` needs, and each is refused on the same grounds. The cameras must differ and
    share one image size.

    `singles` are the cameras' own fits from `solve`, in the same order, if they are at hand.
    ADR 0020 fits each camera alone first, so they usually are. The joint fit starts from
    them. Without them it fits each camera alone first, without the held-back error.
    """
    if len(cameras) < 2:
        raise ValueError("a joint fit needs at least 2 cameras. Use solver.solve for one.")
    ids = [clicks.camera_id for clicks, _ in cameras]
    if len(set(ids)) < len(ids):
        raise ValueError(f"a joint fit needs each camera once, and these are {ids}")
    sizes = {(clicks.image_size.width, clicks.image_size.height) for clicks, _ in cameras}
    if len(sizes) > 1:
        raise ValueError(
            f"a lens group's cameras must share one image size, and these have {sizes}"
        )
    if singles is not None and [c.camera_id for c in singles] != ids:
        raise ValueError(
            f"the single fits are for {[c.camera_id for c in singles]}, and the clicks for {ids}"
        )
    if singles is not None and any(
        (c.image_size.width, c.image_size.height) not in sizes for c in singles
    ):
        raise ValueError(f"the single fits must have the clicks' image size, {sizes}")

    problems = [_Problem.from_clicks(clicks) for clicks, _ in cameras]
    for camera_id, problem in zip(ids, problems, strict=True):
        _named(camera_id, problem.check_enough_keypoints)
    group = _Group(problems)

    if singles is None:
        starts = [
            _named(camera_id, lambda p=problem: _best_fit(p))
            for camera_id, problem in zip(ids, problems, strict=True)
        ]
    else:
        starts = [_params(c, p) for c, p in zip(singles, problems, strict=True)]
    x = _fit(group, group.start(starts), what="the joint fit", from_far=True)

    results = []
    for i, ((clicks, setup), problem) in enumerate(zip(cameras, problems, strict=True)):
        params = group.camera_params(x, i)
        camera = _calibration(clicks, setup, params, error_px=0.0)
        _named(ids[i], lambda c=camera, p=problem: _check_camera(c, farthest_px=p.farthest_px))

        held_back: dict[FloorKeypoint, float] = {}
        for n, name in enumerate(problem.keypoint_names):
            without = group.without_keypoint(i, n)
            refit = _fit(without, x, what=f"the joint refit without {ids[i]} {name}")
            pixel = _project(
                without.camera_params(refit, i),
                problem.keypoint_court[n : n + 1],
                problem.image_size,
            )[0]
            held_back[name] = float(np.linalg.norm(pixel - problem.keypoint_px[n]))

        record = camera.model_dump(by_alias=True)
        record.update(
            reprojection_error_px=float(np.mean(list(held_back.values()))),
            visible_region=_named(ids[i], lambda c=camera: visible_region(c)),
        )
        fit = CalibrationFit(
            camera=CameraCalibration.model_validate(record),
            held_back_px=held_back,
            warnings=setup_warnings(clicks, setup),
        )
        d = group.correction(x, i)
        results.append(JointCamera(fit=fit, correction=LensCorrection(*map(float, d))))

    return JointFit(focal=float(np.exp(x[0])), k1=float(x[1]), k2=float(x[2]), cameras=results)


def _named(camera_id: str, step: Callable[[], T]) -> T:
    """Run a step, and name the camera in any refusal it raises."""
    try:
        return step()
    except CalibrationError as error:
        raise type(error)(f"camera {camera_id}: {error}") from error


def _params(camera: CameraCalibration, problem: _Problem) -> np.ndarray:
    """A single fit as solver parameters, with the net tops at their rule-book heights."""
    params = np.zeros(9 + len(problem.net_names))
    params[:3] = camera.rotation
    params[3:6] = camera.translation
    params[6] = np.log(camera.intrinsics.fx / camera.image_size.height)
    params[7:9] = (camera.distortion.k1, camera.distortion.k2)
    params[9:] = -problem.net_court[:, 2]
    return params


# The group's parameters:
# shared log(f / image height), k1, k2 (3), then for each camera its pose (6), its lens
# correction (3) and its net top heights.


class _Group:
    def __init__(self, problems: list[_Problem]) -> None:
        self.problems = problems
        self.height = problems[0].image_size[1]
        self.offsets: list[int] = []
        at = 3
        for problem in problems:
            self.offsets.append(at)
            at += 9 + len(problem.net_names)
        self.size = at

    def own_slice(self, i: int) -> slice:
        return slice(self.offsets[i], self.offsets[i] + 9 + len(self.problems[i].net_names))

    def correction(self, x: np.ndarray, i: int) -> np.ndarray:
        return x[self.own_slice(i)][6:9]

    def camera_params(self, x: np.ndarray, i: int) -> np.ndarray:
        """Camera `i`'s parameters in the single-camera layout, with its own lens."""
        params = x[self.own_slice(i)].copy()
        params[_LENS] = x[:3] + params[_LENS]
        return params

    def start(self, singles: list[np.ndarray]) -> np.ndarray:
        """Each camera's own fit for its pose, the median lens for the shared lens, and no
        corrections."""
        x = np.zeros(self.size)
        x[:3] = np.median([single[_LENS] for single in singles], axis=0)
        for i, single in enumerate(singles):
            own = single.copy()
            own[_LENS] = 0.0
            x[self.own_slice(i)] = own
        return x

    def without_keypoint(self, i: int, n: int) -> "_Group":
        problems = list(self.problems)
        problems[i] = problems[i].without_keypoint(n)
        return _Group(problems)

    def camera_residuals(self, x: np.ndarray, i: int) -> np.ndarray:
        return self.problems[i].click_residuals(self.camera_params(x, i))

    def prior_residuals(self, x: np.ndarray) -> np.ndarray:
        """The weak prior on the shared lens, then each camera's tight correction prior."""
        shared = np.zeros(9)
        shared[_LENS] = x[:3]
        prior = PRIOR_PX * self.height
        sigmas = np.array([CORRECTION_LOG_FOCAL_SIGMA, CORRECTION_K1_SIGMA, CORRECTION_K2_SIGMA])
        parts = [self.problems[0].lens_prior(shared)]
        parts.extend(self.correction(x, i) / sigmas * prior for i in range(len(self.problems)))
        return np.concatenate(parts)

    def residuals(self, x: np.ndarray) -> np.ndarray:
        cameras = [self.camera_residuals(x, i) for i in range(len(self.problems))]
        return np.concatenate([*cameras, self.prior_residuals(x)])

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        """The residuals' forward difference Jacobian.

        Each camera's block is differenced in its own parameters only. Its shared lens columns
        are its correction's columns, since only their sum enters its clicks. The priors don't
        touch the clicks, so they are differenced on their own.
        """
        blocks = []
        for i in range(len(self.problems)):
            own = np.arange(self.size)[self.own_slice(i)]
            camera = partial(self.camera_residuals, i=i)
            base = camera(x)
            block = np.zeros((len(base), self.size))
            for c in own:
                block[:, c] = _difference(camera, x, c, base)
            block[:, :3] = block[:, own[6:9]]
            blocks.append(block)
        base = self.prior_residuals(x)
        block = np.zeros((len(base), self.size))
        for c in [*range(3), *(at + k for at in self.offsets for k in range(6, 9))]:
            block[:, c] = _difference(self.prior_residuals, x, c, base)
        blocks.append(block)
        return np.concatenate(blocks)


def _difference(
    residuals: Callable[[np.ndarray], np.ndarray], x: np.ndarray, c: int, base: np.ndarray
) -> np.ndarray:
    """The forward difference of `residuals` in parameter `c`, as scipy's "2-point"."""
    step = _STEP * max(1.0, abs(x[c]))
    moved = x.copy()
    moved[c] += step
    return (residuals(moved) - base) / step


def _fit(group: _Group, start: np.ndarray, *, what: str, from_far: bool = False) -> np.ndarray:
    """`solver._fit` for a group: a plain pass from far starts, then the robust loss."""
    from scipy.optimize import least_squares

    stages = [
        ("linear", 1.0, PLAIN_MAX_EVALUATIONS),
        ("soft_l1", ROBUST_SCALE * group.height, MAX_EVALUATIONS),
    ]
    x = start
    for loss, scale, cap in stages if from_far else stages[1:]:
        result = least_squares(
            group.residuals,
            x,
            # scipy's stubs type `jac` as a method name only, but it takes a callable.
            jac=group.jacobian,  # pyright: ignore[reportArgumentType]
            loss=loss,
            f_scale=scale,
            x_scale="jac",
            max_nfev=cap,
        )
        if result.status <= 0 or not np.isfinite(result.x).all():
            raise FitDidNotConverge(
                f"{what} didn't converge after {result.nfev} evaluations ({result.message}). "
                "Check each camera's clicks for a misplaced or misnamed point, or fit the "
                "cameras alone."
            )
        x = result.x
    return x
