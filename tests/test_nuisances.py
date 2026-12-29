"""The nuisance strategies of the calibrator (spec §9) on the on-off counting model."""

import functools

import numpy as np
import pytest
from sklearn.base import clone

import fabulous as fab
from fabulous.examples._counting import _on_off_log_likelihood
from tests.exact_coverage import LEVELS, SEEDS

# the budget warning, at 2,000 pairs, and the extrapolation warning at the grids' edges
pytestmark = pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")

MODEL = fab.examples.OnOff()
NUISANCE_GRID = fab.Grid.regular(MODEL.nuisance_range, 9)
STATISTIC = fab.Statistic(
    # λ(x; θ) from the first column of the parameters, so that the same statistic serves
    # a calibrator fitted on (θ, ν) without nuisance strategy
    lambda theta, x: MODEL.evaluate(theta[:, :1], x, statistic="fixed_background"),
    discrete=True,
)
THETA = np.linspace(0, MODEL.theta_max, 6)[:, None]


def _joint(theta):
    # each θ paired with every point of the nuisance grid, θ-major
    g = len(NUISANCE_GRID)
    return np.column_stack(
        [np.repeat(theta, g, axis=0), np.tile(NUISANCE_GRID.points, (len(theta), 1))]
    )


def _pairs(n, seed):
    rng = np.random.default_rng([seed, n])
    parameters = MODEL.prior.sample(n, rng=rng)
    return parameters, MODEL.simulate(parameters, rng=rng)


@functools.cache
def _fit(n, seed, method="partition", levels=None, nuisance="max"):
    # the calibrator of a strategy; with nuisance None, the joint one fitted on (θ, ν),
    # which learns the same calibration as "max" from the same data and seed
    parameters, x = _pairs(n, seed)
    if nuisance is None:
        calibrator = fab.Calibrator(STATISTIC, method=method, levels=levels, random_state=seed)
        return calibrator.fit(parameters, x)
    grid = NUISANCE_GRID if nuisance == "max" else None
    calibrator = fab.Calibrator(
        STATISTIC,
        method=method,
        levels=levels,
        nuisance=nuisance,
        nuisance_grid=grid,
        random_state=seed,
    )
    return calibrator.fit(parameters, x, theta_dim=1)


def test_max_cutoffs_are_the_maximum_over_the_nuisance_grid_of_the_joint_cutoffs():
    # the supremum over the composite null θ = θ₀, not the minimum, which under-covers
    expected = _fit(2_000, 0, nuisance=None).critical_values(_joint(THETA), LEVELS)
    np.testing.assert_array_equal(
        _fit(2_000, 0).critical_values(THETA, LEVELS),
        expected.reshape(len(THETA), -1, len(LEVELS)).max(axis=1),
    )


@pytest.mark.parametrize("randomize", [False, True])
def test_max_pvalues_are_the_maximum_over_the_nuisance_grid_of_the_joint_pvalues(randomize):
    x = _pairs(2_000, 0)[1][:5]
    values = _fit(2_000, 0).pvalues(THETA, x, randomize=randomize, rng=1).values
    joint = _fit(2_000, 0, nuisance=None)
    expected = joint.pvalues(_joint(THETA), x, randomize=randomize, rng=1).values
    np.testing.assert_array_equal(values, expected.reshape(5, len(THETA), -1).max(axis=2))


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # six points of θ, by design
def test_max_sets_agree_with_their_cutoffs_and_with_contains():
    calibrator = _fit(2_000, 0, "quantile", 0.9)
    x = _pairs(2_000, 0)[1][:20]
    grid = fab.Grid(THETA)
    sets = calibrator.confidence_sets(grid, x, 0.9)
    t = STATISTIC.grid(grid, x)
    np.testing.assert_array_equal(sets.mask[:, 0], t <= calibrator.critical_values(THETA, 0.9))
    inside = sets.contains(np.repeat(THETA[2:3], 20, axis=0))
    np.testing.assert_array_equal(inside[:, 0], sets.mask[:, 0, 2])


def test_the_extrapolation_warning_counts_values_of_theta_not_pairs_with_the_nuisance():
    with pytest.warns(fab.CalibrationWarning, match="2 of 3 parameter values"):
        _fit(2_000, 0).critical_values([[1.0], [8.0], [9.0]], 0.9)


def test_average_calibrates_on_the_parameters_of_interest_alone():
    parameters, x = _pairs(2_000, 0)
    alone = fab.Calibrator(STATISTIC, method="partition", random_state=0).fit(parameters[:, :1], x)
    np.testing.assert_array_equal(
        _fit(2_000, 0, nuisance="average").critical_values(THETA, LEVELS),
        alone.critical_values(THETA, LEVELS),
    )


@pytest.mark.parametrize(
    ("make", "fit", "error", "match"),
    [
        (lambda: fab.Calibrator(nuisance="min"), {}, ValueError, "nuisance must"),
        (
            lambda: fab.Calibrator(method="marginal_conformal", nuisance_grid=NUISANCE_GRID),
            {},
            ValueError,
            "no effect",
        ),
        (
            lambda: fab.Calibrator(nuisance="average", nuisance_grid=NUISANCE_GRID),
            {},
            ValueError,
            "takes no grid",
        ),
        (
            lambda: fab.Calibrator(method="marginal_conformal"),
            {"theta_dim": 1},
            ValueError,
            "nuisance_grid",
        ),
        (
            lambda: fab.Calibrator(method="partition", nuisance_grid=[[0.0, 1.0]]),
            {},
            ValueError,
            "no parameter of interest",
        ),
        (
            lambda: fab.Calibrator(method="partition", nuisance_grid=[[0.0, 1.0]]),
            {"theta_dim": 1},
            ValueError,
            "dimension 2",
        ),
        (
            lambda: fab.Calibrator(method="marginal_conformal"),
            {"theta_dim": 3},
            ValueError,
            "at most 2",
        ),
        (
            lambda: fab.Calibrator(method="marginal_conformal"),
            {"theta_dim": 1.0},
            TypeError,
            "theta_dim",
        ),
    ],
)
def test_invalid_nuisance_settings_raise_naming_the_argument(make, fit, error, match):
    parameters = MODEL.prior.sample(50, rng=0)
    with pytest.raises(error, match=match):
        make().fit_statistics(parameters, np.arange(50.0), **fit)


def test_a_nuisance_grid_implies_theta_dim_so_a_clone_fits_the_same_columns():
    parameters = MODEL.prior.sample(500, rng=0)
    t = np.abs(parameters[:, 0] - 2.0)
    calibrator = fab.Calibrator(method="partition", nuisance_grid=NUISANCE_GRID, random_state=1)
    explicit = calibrator.fit_statistics(parameters, t, theta_dim=1)
    inferred = clone(calibrator).fit_statistics(parameters, t)
    theta = [[0.5], [2.0]]
    np.testing.assert_array_equal(
        inferred.critical_values(theta, 0.9), explicit.critical_values(theta, 0.9)
    )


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
    theta, levels = MIDPOINTS[:, :1], tuple(LEVELS)
    joint = _fit(N, seed, "quantile", levels, nuisance=None).critical_values(_joint(theta), LEVELS)
    cutoffs = {
        "max": _fit(N, seed, "quantile", levels).critical_values(theta, LEVELS),
        "average": _fit(N, seed, "quantile", levels, "average").critical_values(theta, LEVELS),
        "min": joint.reshape(len(theta), len(NUISANCE_GRID), -1).min(axis=1),
    }
    covered = {name: np.empty((len(MIDPOINTS), len(LEVELS))) for name in cutoffs}
    for rows in np.array_split(np.arange(len(MIDPOINTS)), 16):
        law = MODEL.law(MIDPOINTS[rows], statistic="fixed_background")
        for name, values in cutoffs.items():
            covered[name][rows] = np.column_stack(
                [law.cdf(values[rows, j]) for j in range(len(LEVELS))]
            )
    return covered


@pytest.mark.slow
@pytest.mark.xdist_group("nuisance-coverage")  # one worker fits _coverage once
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
# the other examples (RECORDED in tests/exact_coverage.py). Lower these when a change
# lowers them; they were remeasured when the default learner became NeuralQuantile
# (#154), and a negative mean is a surplus. For comparison, "average" has worst deficits
# of 0.60 to 0.64, 0.42 to 0.50 and 0.28 to 0.35 over the same seeds, at the largest ν.
RECORDED_MAX = ([0.013, -0.006, -0.004], [0.028, 0.020, 0.006])


@pytest.mark.slow
@pytest.mark.xdist_group("nuisance-coverage")  # one worker fits _coverage once
def test_max_worst_local_deficit_does_not_regress_from_its_recorded_value():
    mean, sd = (np.array(values) for values in RECORDED_MAX)
    deficit = np.array([LEVELS - _coverage(seed)["max"].min(axis=0) for seed in SEEDS])
    assert (deficit.mean(axis=0) <= mean + 3 * sd).all()


class _DiscreteACORE(fab.ACORE):
    discrete = True  # a function of the counts


class _OnOffRatio:
    # the exact log likelihood of OnOff at (θ, ν), a ratio estimator up to a function of
    # x alone, which cancels in ACORE
    def log_ratio(self, parameters, x):
        means = MODEL._means(np.asarray(parameters))
        x = np.asarray(x)
        return _on_off_log_likelihood(x[:, 0], x[:, 1], means[:, 0], means[:, 1])


@pytest.mark.slow
def test_acore_with_a_nuisance_reference_covers_on_average_over_the_proposal_with_max():
    # ACORE profiled over the nuisance grid, calibrated with "max" on 10,000 pairs: on
    # average over the proposal a quantile calibration covers at least 1 − α up to the
    # sampling error √(α(1 − α)/n) of its fitted fraction (see the test above), here
    # estimated on 4,000 fresh pairs, whose binomial error √(α(1 − α)/m) adds to it.
    # This checks that the statistic runs through the calibration end to end; the
    # reduction over ν itself is checked against a direct computation in
    # tests/test_statistics.py. The reference halves the nuisance grid's spacing in ν
    # (0.05) and uses 0.125 in θ, a fraction of the signal's resolution, about 1/s
    statistic = _DiscreteACORE(
        _OnOffRatio(),
        reference=fab.Grid.regular([[0, MODEL.theta_max], MODEL.nuisance_range], [41, 17]),
        nuisance_reference=NUISANCE_GRID,
    )
    parameters, x = _pairs(N, 0)
    calibrator = fab.Calibrator(
        statistic, levels=LEVELS, nuisance_grid=NUISANCE_GRID, random_state=0
    )
    calibrator.fit(parameters, x, theta_dim=1)
    fresh, observed = _pairs(4_000, 1)
    t = statistic.paired(fresh[:, :1], observed)
    covered = (t[:, None] <= calibrator.critical_values(fresh[:, :1], LEVELS)).mean(axis=0)
    sd = np.sqrt(LEVELS * (1 - LEVELS) * (1 / N + 1 / 4_000))
    assert (covered >= LEVELS - 3 * sd).all()
