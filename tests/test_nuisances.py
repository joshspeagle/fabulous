"""The nuisance strategies of the calibrator (spec §9) on the on-off counting model."""

import functools
import warnings

import numpy as np
import pytest

import fabulous as fab
from tests.exact_coverage import LEVELS, SEEDS

MODEL = fab.examples.OnOff()
NUISANCE_GRID = fab.Grid.regular(MODEL.nuisance_range, 9)


def _statistic(name):
    # λ(x; θ) from the first column of the parameters, so that the same statistic serves
    # a calibrator fitted on (θ, ν) without nuisance strategy
    def evaluate(x, theta):
        return MODEL.evaluate(x, theta[:, :1], statistic=name)

    return fab.Statistic(evaluate, discrete=True)


def _pairs(n, seed):
    rng = np.random.default_rng([seed, n])
    parameters = MODEL.prior.sample(n, rng=rng)
    return parameters, MODEL.simulate(parameters, rng=rng)


def _fit(n, seed, method="partition", levels=None, **nuisance):
    # the calibrator of the strategy, and the joint one fitted on (θ, ν) with the same
    # statistic, data and seed, so that both learn the same calibration
    parameters, x = _pairs(n, seed)
    statistic = _statistic("fixed_background")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator = fab.Calibrator(statistic, method=method, levels=levels, **nuisance)
        calibrator.fit(parameters, x, theta_dim=1, rng=seed)
        joint = fab.Calibrator(statistic, method=method, levels=levels)
        joint.fit(parameters, x, rng=seed)
    return calibrator, joint, parameters, x


THETA = np.linspace(0, MODEL.theta_max, 6)[:, None]
POINTS = np.column_stack(
    [np.repeat(THETA[:, 0], len(NUISANCE_GRID)), np.tile(NUISANCE_GRID.points[:, 0], len(THETA))]
)


def test_max_cutoffs_are_the_maximum_over_the_nuisance_grid_of_the_joint_cutoffs():
    # the supremum over the composite null θ = θ₀, not the minimum, which under-covers
    calibrator, joint, _, _ = _fit(2_000, 0, nuisance_grid=NUISANCE_GRID)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        expected = joint.critical_values(POINTS, LEVELS).reshape(len(THETA), -1, len(LEVELS))
        np.testing.assert_array_equal(
            calibrator.critical_values(THETA, LEVELS), expected.max(axis=1)
        )


@pytest.mark.parametrize("randomize", [False, True])
def test_max_pvalues_are_the_maximum_over_the_nuisance_grid_of_the_joint_pvalues(randomize):
    calibrator, joint, _, x = _fit(2_000, 0, nuisance_grid=NUISANCE_GRID)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        values = calibrator.pvalues(x[:5], THETA, randomize=randomize, rng=1).values
        expected = joint.pvalues(x[:5], POINTS, randomize=randomize, rng=1).values
    np.testing.assert_array_equal(values, expected.reshape(5, len(THETA), -1).max(axis=2))


def test_max_sets_agree_with_their_cutoffs_and_with_contains():
    calibrator, _, _, x = _fit(2_000, 0, method="quantile", levels=0.9, nuisance_grid=NUISANCE_GRID)
    grid = fab.Grid(THETA)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        warnings.simplefilter("ignore", fab.GridWarning)  # six points of θ, by design
        sets = calibrator.confidence_sets(x[:20], grid, 0.9)
        t = _statistic("fixed_background").grid(x[:20], grid)
        np.testing.assert_array_equal(sets.mask[:, 0], t <= calibrator.critical_values(THETA, 0.9))
        inside = sets.contains(np.repeat(THETA[2:3], 20, axis=0))
    np.testing.assert_array_equal(inside[:, 0], sets.mask[:, 0, 2])


def test_average_calibrates_on_the_parameters_of_interest_alone():
    parameters, x = _pairs(2_000, 0)
    statistic = _statistic("fixed_background")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        average = fab.Calibrator(statistic, method="partition", nuisance="average")
        average.fit(parameters, x, theta_dim=1, rng=0)
        alone = fab.Calibrator(statistic, method="partition").fit(parameters[:, :1], x, rng=0)
        np.testing.assert_array_equal(
            average.critical_values(THETA, LEVELS), alone.critical_values(THETA, LEVELS)
        )


@pytest.mark.parametrize(
    ("make", "fit", "error", "match"),
    [
        (lambda: fab.Calibrator(nuisance="min"), None, ValueError, "nuisance must"),
        (
            lambda: fab.Calibrator(nuisance="average", nuisance_grid=NUISANCE_GRID),
            None,
            ValueError,
            "takes no grid",
        ),
        (lambda: fab.Calibrator(method="conformal"), {"theta_dim": 1}, ValueError, "nuisance_grid"),
        (
            lambda: fab.Calibrator(method="conformal", nuisance_grid=NUISANCE_GRID),
            {},
            ValueError,
            "needs theta_dim",
        ),
        (
            lambda: fab.Calibrator(method="conformal", nuisance_grid=[[0.0, 1.0]]),
            {"theta_dim": 1},
            ValueError,
            "dimension 2",
        ),
        (lambda: fab.Calibrator(method="conformal"), {"theta_dim": 3}, ValueError, "at most 2"),
        (lambda: fab.Calibrator(method="conformal"), {"theta_dim": 1.0}, TypeError, "theta_dim"),
    ],
)
def test_invalid_nuisance_settings_raise_naming_the_argument(make, fit, error, match):
    parameters = MODEL.prior.sample(50, rng=0)
    with pytest.raises(error, match=match):
        make().fit_statistics(parameters, np.arange(50.0), **fit)


# Coverage on the proposal, uniform on [0, 5] × [0.6, 1.4]: the exact coverage C(θ, ν) =
# P(λ(X; θ) ≤ ĉ_α(θ)) at 40 × 16 midpoints, whose mean is the coverage averaged over the
# proposal up to a quadrature error below 10⁻³ (a jump of C, at most one atom of about
# 0.03, over one of 40 cells), far below the tolerances. The fixed-background statistic
# is the case where the strategy decides validity: its law moves strongly with ν.
N = 10_000
MIDPOINTS = np.stack(
    np.meshgrid(
        (np.arange(40) + 0.5) / 40 * MODEL.theta_max,
        MODEL.nuisance_range[0]
        + (np.arange(16) + 0.5) / 16 * (MODEL.nuisance_range[1] - MODEL.nuisance_range[0]),
        indexing="ij",
    ),
    axis=-1,
).reshape(-1, 2)


@functools.cache
def _coverage(seed):
    # the coverage at each midpoint and level, (640, 3), of "max", of "average", and of
    # the minimum over the nuisance grid of the joint cutoffs
    calibrator, joint, parameters, x = _fit(
        N, seed, "quantile", LEVELS, nuisance_grid=NUISANCE_GRID
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        average = fab.Calibrator(
            _statistic("fixed_background"), levels=LEVELS, nuisance="average"
        ).fit(parameters, x, theta_dim=1, rng=seed)
        theta = MIDPOINTS[:, :1]
        g = len(NUISANCE_GRID)
        joint_points = np.column_stack(
            [np.repeat(theta, g, axis=0), np.tile(NUISANCE_GRID.points, (len(theta), 1))]
        )
        cutoffs = {
            "max": calibrator.critical_values(theta, LEVELS),
            "average": average.critical_values(theta, LEVELS),
            "min": joint.critical_values(joint_points, LEVELS).reshape(len(theta), g, -1).min(1),
        }
    covered = {name: np.empty((len(MIDPOINTS), len(LEVELS))) for name in cutoffs}
    for rows in np.array_split(np.arange(len(MIDPOINTS)), 16):
        law = MODEL.law(MIDPOINTS[rows], statistic="fixed_background")
        for name, values in cutoffs.items():
            covered[name][rows] = np.column_stack([law.cdf(values[rows, j]) for j in range(3)])
    return covered


@pytest.mark.slow
def test_max_and_average_cover_on_average_over_the_proposal_and_min_does_not():
    # The pinball loss puts a fraction 1 − α of the calibration statistics below a fitted
    # quantile, so averaged over the proposal a quantile calibration covers 1 − α up to
    # that fraction's sampling error, standard deviation √(α(1 − α)/n), or more for a
    # discrete statistic (spec §7.2). "average" is such a calibration on θ; "max" covers
    # at least as much as the joint calibration on (θ, ν) at the nuisance grid's points.
    # The minimum under-covers by far more than ten such deviations, so the test would
    # catch it.
    sd = np.sqrt(LEVELS * (1 - LEVELS) / N)
    for seed in SEEDS:
        mean = {name: values.mean(axis=0) for name, values in _coverage(seed).items()}
        assert (mean["max"] >= LEVELS - 3 * sd).all()
        assert (mean["average"] >= LEVELS - 3 * sd).all()
        assert (mean["min"] < LEVELS - 10 * sd).all()


# The worst deficit of "max" over the midpoints at n = 10,000 per level, mean and standard
# deviation over the five seeds, as measured for this implementation (DECISIONS #27): the
# local error of the joint quantile calibration on (θ, ν), like the recorded deficits of
# the other examples (tests/test_calibration_coverage.py). Lower these when a change
# lowers them. For comparison, "average" has worst deficits of 0.60 to 0.64, 0.40 to 0.60
# and 0.30 to 0.47 over the same seeds, at the largest ν.
RECORDED_MAX = ([0.052, 0.031, 0.027], [0.023, 0.017, 0.012])


@pytest.mark.slow
def test_max_worst_local_deficit_does_not_regress_from_its_recorded_value():
    mean, sd = (np.array(values) for values in RECORDED_MAX)
    deficit = np.array([LEVELS - _coverage(seed)["max"].min(axis=0) for seed in SEEDS])
    assert (deficit.mean(axis=0) <= mean + 3 * sd).all()
