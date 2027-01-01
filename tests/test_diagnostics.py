"""The coverage diagnostics (spec §10, test-plan §3 and §4)."""

import functools
import re
import tracemalloc
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import fabulous as fab
from fabulous.calibration.backends import NeuralQuantile
from fabulous.diagnostics._estimate import _binned

MODEL = fab.examples.GaussianMean()
STATISTIC = fab.Waldo.from_moments(MODEL.posterior.mean, MODEL.posterior.cov)
# the default network in a twentieth of its steps: the diagnostics, not the learner, are
# under test
QUICK = NeuralQuantile(epochs=5)


@functools.cache
def _calibrator():
    theta = MODEL.prior.sample(5_000, rng=0)
    calibrator = fab.Calibrator(STATISTIC, levels=[0.68, 0.9], estimator=QUICK, random_state=2)
    return calibrator.fit(theta, MODEL.simulate(theta, rng=1)), theta


ON_OFF = fab.examples.OnOff()


@functools.cache
def _nuisance_calibrator():
    # of a statistic whose law moves strongly with ν, so that coverage does too
    parameters = ON_OFF.prior.sample(4_000, rng=0)
    calibrator = fab.Calibrator(
        ON_OFF.statistic("fixed_background"),
        method="partition",
        levels=0.9,
        nuisance_grid=fab.Grid.regular(ON_OFF.nuisance_range, 3),
        random_state=2,
    )
    x = ON_OFF.simulate(parameters, rng=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)  # few pairs
        return calibrator.fit(parameters, x), parameters


def _fresh(n, seed):
    theta = MODEL.prior.sample(n, rng=seed)
    return theta, MODEL.simulate(theta, rng=seed + 1)


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # a three-point grid
def test_data_reuse_warns_with_the_count_for_any_shared_row_and_not_otherwise():
    calibrator, theta = _calibrator()
    fresh, x = _fresh(50, 10)
    mixed = np.vstack([fresh[:45], theta[:5]])
    sets = calibrator.confidence_sets([[-4.0], [0.0], [4.0]], x, 0.9)
    with pytest.warns(fab.DataReuseWarning, match="5 of 50"):
        fab.coverage(sets, mixed, n_boot=0, rng=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", fab.DataReuseWarning)
        fab.coverage(sets, fresh, n_boot=0, rng=0)


def _reused(calibration, held_out):
    # whether a check on the held-out θ reports that they are among the calibration's
    statistic = fab.Statistic(lambda theta, x: x)
    calibrator = fab.Calibrator(statistic, method="marginal_conformal", levels=0.9)
    calibrator.fit(calibration, np.arange(len(calibration)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calibrator.contains(held_out, np.arange(len(held_out)))
    return any(warning.category is fab.DataReuseWarning for warning in caught)


def test_reuse_is_found_in_float32_copies():
    theta = _fresh(400, 11)[0]
    single = theta.astype(np.float32)
    assert _reused(theta, single) and _reused(single, theta)
    assert _reused(single, np.vstack([single[:40], _fresh(360, 13)[0].astype(np.float32)]))


def test_independent_theta_in_float32_are_not_reuse_though_some_values_repeat():
    rng = np.random.default_rng(12)

    def uniform(n):
        return rng.random((n, 1), np.float32)

    assert not _reused(uniform(100_000), uniform(2_000))
    # a tenth of the calibration θ, and all the held-out θ, in one narrow range
    calibration = np.vstack([uniform(90_000) * 20 - 10, 1 + uniform(10_000) / 50])
    assert not _reused(calibration, 1 + uniform(2_000) / 50)
    days = 2_460_000 + rng.random((2, 400, 1))  # 5 values in float32
    assert not _reused(days[0], days[1]) and not _reused(days[0], days[1].astype(np.float32))


def test_indicators_of_sets_are_decided_at_the_true_theta_not_its_nearest_grid_point():
    calibrator, _ = _calibrator()
    theta, x = _fresh(300, 20)
    grid = fab.Grid([[-4.0], [0.0], [4.0]])  # far from most θ, so snapping would differ
    sets = calibrator.confidence_sets(grid, x, 0.9)
    report = fab.coverage(sets, theta, grid=[[0.0]], bins=1, n_boot=0, rng=0)
    expected = sets.contains(theta)[:, 0]
    nearest = np.abs(theta - grid.points[:, 0]).argmin(axis=1)
    assert (sets.mask[np.arange(300), 0, nearest] != expected).any()
    assert report.bins.estimate[0] == expected.mean()


def test_clopper_pearson_intervals_match_their_closed_forms():
    # all covered: lower = (α/2)^(1/n); none covered: upper = 1 − (α/2)^(1/n), α = 0.05;
    # and the beta quantiles of the general case (Clopper and Pearson, 1934)
    n = 40
    for inside, bound in ((True, 0.025 ** (1 / n)), (False, 1 - 0.025 ** (1 / n))):
        report = fab.coverage_exact(
            lambda x, inside=inside: lambda theta: np.full(len(theta), inside),
            MODEL.simulate,
            [[0.0]],
            n_rep=n,
            level=0.9,
            rng=0,
        )
        np.testing.assert_allclose(report.lower if inside else report.upper, [bound])
    indicators = np.arange(n) < 31
    report = fab.coverage(indicators, np.zeros((n, 1)), level=0.9, bins=1, n_boot=0, rng=0)
    np.testing.assert_allclose(report.bins.lower, [stats.beta.ppf(0.025, 31, 10)])
    np.testing.assert_allclose(report.bins.upper, [stats.beta.ppf(0.975, 32, 9)])


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # a three-point grid
# a θ outside the calibration's does not change agreement with contains
@pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")
def test_expected_coverage_of_sets_is_the_fraction_covered_at_each_of_their_levels():
    calibrator, _ = _calibrator()
    theta, x = _fresh(300, 30)
    sets = calibrator.confidence_sets([[-4.0], [0.0], [4.0]], x, [0.68, 0.9])
    report = fab.expected_coverage(sets, theta)
    np.testing.assert_array_equal(report.levels, [0.68, 0.9])
    np.testing.assert_array_equal(report.estimate, sets.contains(theta).mean(axis=0))
    assert report.n == 300


def test_expected_coverage_takes_one_level_of_indicators_as_a_vector_or_a_column():
    covered = np.arange(40) < 31
    vector = fab.expected_coverage(covered, np.zeros((40, 1)), levels=0.9)
    column = fab.expected_coverage(covered[:, None], np.zeros((40, 1)), levels=[0.9])
    np.testing.assert_array_equal(vector.estimate, [31 / 40])
    for name in ("estimate", "lower", "upper"):
        np.testing.assert_array_equal(getattr(vector, name), getattr(column, name))


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # a one-point grid
def test_coverage_exact_decides_membership_of_sets_at_the_true_theta():
    calibrator, _ = _calibrator()
    rng = np.random.default_rng(0)
    report = fab.coverage_exact(
        lambda x: calibrator.confidence_sets([[0.0]], x, [0.68, 0.9]),
        MODEL.simulate,
        [[0.0], [1.0]],
        n_rep=200,
        level=0.68,
        rng=rng,
    )
    theta = np.repeat([[0.0], [1.0]], 200, axis=0)
    x = MODEL.simulate(theta, rng=np.random.default_rng(0))
    cutoffs = calibrator.critical_values(theta, 0.68)
    expected = (STATISTIC.paired(theta, x) <= cutoffs).reshape(2, -1)
    np.testing.assert_array_equal(report.estimate, expected.mean(axis=1))
    assert report.level == 0.68


def test_hpd_indicators_match_the_gaussian_posterior_interval():
    # the exact posterior N(kx, v): its HPD region at 0.9 is kx ± z₀.₉₅ √v
    theta, x = _fresh(400, 30)
    grid = fab.Grid.regular([-12, 12], 4801)
    inside = fab.hpd_indicators(MODEL.posterior, theta, x, grid, 0.9)
    distance = np.abs(MODEL.shrinkage * x - theta)[:, 0] / np.sqrt(MODEL.variance)
    clear = np.abs(distance - stats.norm.ppf(0.95)) > 0.01  # off the grid's resolution
    np.testing.assert_array_equal(inside[clear], distance[clear] <= stats.norm.ppf(0.95))


def test_hpd_indicators_at_several_levels_are_those_of_each_level_in_its_column():
    theta, x = _fresh(50, 40)
    grid = fab.Grid.regular([-6, 6], 241)
    several = fab.hpd_indicators(MODEL.posterior, theta, x, grid, [0.5, 0.9])
    for j, level in enumerate([0.5, 0.9]):
        np.testing.assert_array_equal(
            several[:, j], fab.hpd_indicators(MODEL.posterior, theta, x, grid, level)
        )


def test_coverage_fits_samples_with_too_few_of_one_class_for_early_stopping():
    # one indicator cannot be in both parts of a stratified split
    theta = np.linspace(-1, 1, 40)[:, None]
    report = fab.coverage(np.arange(40) > 0, theta, level=0.9, n_boot=0, rng=0)
    assert np.isfinite(report.estimate).all()


def test_binned_cells_stay_within_the_requested_count_in_several_dimensions():
    rng = np.random.default_rng(0)
    theta = rng.uniform(size=(400, 3))
    bins = _binned(theta, rng.uniform(size=400) < 0.9, 10)
    assert len(bins.size) == 8  # ⌊10^(1/3)⌋ = 2 per axis


class _Normal:
    # the posterior N(x, sd²) on each axis
    def __init__(self, *sd):
        self.sd = sd

    def log_prob(self, theta, x):
        return stats.norm.logpdf(theta, x, self.sd).sum(axis=1)


def _coarse(posterior, theta, x, grid, level=0.9):
    # the numbers of the warning on a grid too coarse for the regions: how many regions, of
    # how many
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fab.hpd_indicators(posterior, theta, x, grid, level)
    assert len(caught) <= 1
    if not caught:
        return None
    assert caught[0].category is fab.GridWarning
    found = re.match(r"(\d+) of (\d+) ", str(caught[0].message))
    return tuple(int(number) for number in found.groups())


@pytest.mark.parametrize("p", [1, 2])
def test_hpd_indicators_warn_on_a_grid_too_coarse_for_the_region_and_not_on_a_fine_one(p):
    # one spacing of 4 standard deviations puts nearly all of the mass on the nearest point,
    # so nearly every region is one point; at a quarter of one the error is below 0.01
    # (DECISIONS #207)
    rng = np.random.default_rng(60)
    x = rng.uniform(-1, 1, size=(200, p))
    theta = x + 0.05 * rng.normal(size=x.shape)
    bounds = [[-1.6, 1.6]] * p
    count, size = _coarse(_Normal(*[0.05] * p), theta, x, fab.Grid.regular(bounds, 17))
    assert count > 150
    assert size == 200
    fine = fab.Grid.regular(bounds, 257)
    assert _coarse(_Normal(*[0.05] * p), theta, x, fine) is None
    # each of the levels counts its own regions
    both = _coarse(_Normal(*[0.05] * p), theta, x, fab.Grid.regular(bounds, 17), [0.9, 0.95])
    assert both[1] == 400


def test_hpd_indicators_warn_on_a_region_one_grid_value_thick_that_holds_many_points():
    # with sd 5 and 0.2 spacings, a region holds about 20 points along the first parameter,
    # of at most 0.08 of the mass each, on one value of the second
    grid = fab.Grid.regular([[-30, 30], [-3, 3]], [61, 7])
    count, size = _coarse(_Normal(5, 0.2), np.zeros((9, 2)), np.zeros((9, 2)), grid)
    assert count == size == 9
    # and at 0.7 spacings it is thick enough
    assert _coarse(_Normal(5, 0.7), np.zeros((9, 2)), np.zeros((9, 2)), grid) is None


def test_hpd_indicators_hold_one_block_of_the_grid_at_a_time():
    # one array of all the pairs takes 8 · 300 · 40,001 bytes = 96 MB; a block of one
    # observation takes 0.3 MB for each of its temporary arrays
    grid = fab.Grid.regular([-6, 6], 40_001)
    theta = np.zeros((300, 1))
    tracemalloc.start()
    fab.hpd_indicators(_Normal(1), theta, theta, grid, 0.9)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 20e6


def test_hpd_indicators_name_the_observation_among_all_of_them_in_an_error():
    class Broken(_Normal):
        def log_prob(self, theta, x):
            return np.where((x == 290)[:, 0] & (theta != 0)[:, 0], np.nan, 0.0)

    # blocks of 65 observations
    x = np.arange(300.0)[:, None]
    grid = fab.Grid.regular([1, 2], 1_001)
    with pytest.raises(ValueError, match="nan at observation 290 and grid point 0"):
        fab.hpd_indicators(Broken(1), np.zeros((300, 1)), x, grid, 0.9)


class _Uniform:
    # the posterior U(0, 1), whatever x
    def log_prob(self, theta, x):
        inside = (theta[:, 0] >= 0) & (theta[:, 0] <= 1)
        return np.where(inside, 0.0, -np.inf)


def test_hpd_indicators_raise_when_the_grid_misses_the_posterior_support():
    grid = fab.Grid.regular([2, 3], 11)
    with pytest.raises(ValueError, match="no finite, positive mass on the grid"):
        fab.hpd_indicators(_Uniform(), [[0.5]], [[0.0]], grid, 0.9)


def test_hpd_indicators_name_log_prob_when_it_returns_the_wrong_shape():
    class Posterior:
        def log_prob(self, theta, x):
            return np.zeros((len(theta), 1))

    with pytest.raises(ValueError, match="log_prob must return shape"):
        fab.hpd_indicators(Posterior(), [[0.5]], [[0.0]], fab.Grid.regular([0, 1], 11), 0.9)


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")
def test_coverage_of_sets_rejects_theta_of_the_wrong_shape_before_the_reuse_check():
    calibrator, theta = _calibrator()
    sets = calibrator.confidence_sets([[0.0]], _fresh(5, 60)[1], 0.9)
    with warnings.catch_warnings():
        warnings.simplefilter("error", fab.DataReuseWarning)
        with pytest.raises(ValueError, match="theta"):
            fab.coverage(sets, theta[:7], n_boot=0, rng=0)


@pytest.mark.filterwarnings("ignore::fabulous.DiagnosticWarning")  # ten pairs
def test_the_estimate_is_the_fit_to_the_pairs_themselves():
    # ten pairs are too few for a split or for early stopping, so a fit by squared error
    # is the mean of the volumes it is given
    volumes = np.random.default_rng(0).exponential(size=10)
    report = fab.power(volumes, np.zeros((10, 1)), grid=[[0.0]], level=0.9, n_boot=0, rng=1)
    np.testing.assert_allclose(report.estimate, [volumes.mean()])


def test_bootstrap_bands_are_the_central_quantiles_of_refits_on_resamples_of_all_pairs():
    # at one θ nothing splits, so a refit gives the fraction covered in its resample of
    # the n pairs, whose count is Binomial(n, p̂): the jth smallest of the refits is that
    # law's quantile at the jth smallest of n_boot uniforms, a Beta(j, n_boot + 1 − j)
    # variable. A band's end lies between the two refits around its position in the
    # sorted ones; each of the four bounds fails by chance with probability at most
    # 0.00025, and all four hold with probability at least 0.999. Over seeds, the test
    # rejects bands 1.4 or 0.7 times as wide as they should be in about 99% of runs or
    # more; 1.2 times passes about two times in three, and 0.8 times one time in two
    n, n_boot, tail = 1_000, 400, 0.00025
    covered = np.arange(n) < 800
    report = fab.coverage(covered, np.zeros((n, 1)), grid=[[0.0]], level=0.9, n_boot=n_boot, rng=0)
    for end, probability in ((report.lower, 0.025), (report.upper, 0.975)):
        j = 1 + int(probability * (n_boot - 1))
        uniform = [
            stats.beta(j, n_boot + 1 - j).ppf(tail),
            stats.beta(j + 1, n_boot - j).ppf(1 - tail),
        ]
        low, high = stats.binom(n, covered.mean()).ppf(uniform) / n
        assert low <= end[0] <= high


def _interval_sets(x, half, grid):
    # the sets x ± half on a grid, of one level
    mask = np.abs(grid.points[:, 0] - np.asarray(x)) <= half
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.GridWarning)
        return fab.ConfidenceSets(mask[:, None, :], grid, 0.9)


def test_power_exact_intervals_hold_the_exact_length_of_a_fixed_width_interval():
    # x ± zσ has length 2zσ at every θ; on a grid of spacing h ≪ σ its expected cell
    # volume differs from that by about exp(−2π²σ²/h²) (Poisson summation over the
    # offset of x), negligible here. Each 95% t interval holds it with probability 0.95,
    # so all five do with probability 0.95⁵ ≈ 0.77: asserted for at least four, which
    # fails by chance with probability 1 − 0.95⁵ − 5 · 0.05 · 0.95⁴ ≈ 0.023
    grid = fab.Grid.regular([-12, 12], 4801)
    half = stats.norm.ppf(0.95) * MODEL.sigma
    report = fab.power_exact(
        lambda x: _interval_sets(x, half, grid),
        MODEL.simulate,
        np.linspace(-4, 4, 5)[:, None],
        n_rep=400,
        rng=0,
    )
    assert ((report.lower <= 2 * half) & (2 * half <= report.upper)).sum() >= 4


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # tail draws at the boundary
def test_power_of_sets_uses_their_volumes_at_the_level_and_warns_on_reuse():
    calibrator, theta = _calibrator()
    fresh, x = _fresh(200, 70)
    mixed = np.vstack([fresh[:195], theta[:5]])
    sets = calibrator.confidence_sets(fab.Grid.regular([-5, 5], 201), x, [0.68, 0.9])
    with pytest.warns(fab.DataReuseWarning, match="5 of 200"):
        report = fab.power(sets, mixed, level=0.68, n_boot=0, rng=0)
    # the volumes of sets at that level alone: those of a column of several levels may
    # differ in the last bit, as a matrix product's rounding depends on its shape
    alone = calibrator.confidence_sets(fab.Grid.regular([-5, 5], 201), x, 0.68)
    expected = fab.power(alone.volume[:, 0], mixed, level=0.68, n_boot=0, rng=0)
    np.testing.assert_array_equal(report.estimate, expected.estimate)
    assert report.level == 0.68


def test_power_exact_gives_a_point_interval_where_the_volume_never_varies():
    grid = fab.Grid.regular([-1, 1], 21)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = fab.power_exact(
            lambda x: _interval_sets(x, 10.0, grid), MODEL.simulate, [[0.0]], n_rep=8, rng=0
        )
    # eight equal volumes: their mean is exact, so the standard error is exactly zero
    np.testing.assert_array_equal([report.lower, report.upper], [report.estimate] * 2)
    np.testing.assert_allclose(report.estimate, [2.0])


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")
def test_power_of_sets_rejects_theta_of_another_dimension_before_the_reuse_check():
    calibrator, _ = _calibrator()
    sets = calibrator.confidence_sets(fab.Grid.regular([-5, 5], 101), _fresh(5, 80)[1], 0.9)
    with pytest.raises(ValueError, match="theta must have shape \\(n, 1\\)"):
        fab.power(sets, np.zeros((5, 3)), n_boot=0, rng=0)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: fab.coverage(np.ones(5, bool), np.zeros((5, 1))), "level is required"),
        (lambda: fab.coverage(np.ones(4, bool), np.zeros((5, 1)), level=0.9), "shape \\(5,\\)"),
        (lambda: fab.coverage(np.ones(5), np.zeros((5, 1)), level=0.9), "bool"),
        (
            lambda: fab.coverage(np.ones(5, bool), np.zeros((5, 1)), level=[0.9, 0.95]),
            "level must be one number",
        ),
        (
            lambda: fab.coverage(np.ones(5, bool), np.zeros((5, 1)), grid=[[0, 0]], level=0.9),
            "grid must have shape \\(n, 1\\)",
        ),
        (lambda: fab.CoverageReport([[0.0]], [1, 2], [0], [1], 0.9), "estimate"),
        *(
            (
                lambda axes=axes: fab.coverage(
                    np.ones(4, bool), np.zeros((4, 2)), level=0.9, axes=axes
                ),
                "axes",
            )
            for axes in ([0, 0], [2], [-1], [], [0.0])
        ),
        (lambda: fab.PowerReport([[0.0]], [1], [0], [1], 0.9, axes=[0, 1]), "axes"),
        (
            lambda: fab.coverage(
                np.ones(4, bool), np.zeros((4, 2)), grid=[[0.0, 0.0]], level=0.9, axes=[1]
            ),
            "one column per column of theta",
        ),
        (lambda: fab.CoverageReport([[0.0]], [1], [0], [1], 0.9).undercovered(-1), "tol"),
        (
            lambda: fab.coverage_exact(lambda x: 3, MODEL.simulate, [[0.0]], n_rep=2),
            "SampledSets or a membership",
        ),
        (lambda: fab.expected_coverage(np.ones(5, bool), np.zeros((5, 1))), "levels is required"),
        (
            lambda: fab.expected_coverage(
                np.ones((5, 3), bool), np.zeros((5, 1)), levels=[0.68, 0.9]
            ),
            "shape \\(5, 2\\)",
        ),
        (
            lambda: fab.expected_coverage(
                _interval_sets([[0.0]], 1.0, fab.Grid([[0.0]])), np.zeros((1, 1)), levels=0.9
            ),
            "levels applies to indicators",
        ),
        (lambda: fab.ExpectedCoverageReport([0.9], [1, 2], [0], [1], 5), "estimate"),
        (
            lambda: fab.ExpectedCoverageReport([0.9], [0.95], [0.96], [0.97], 100),
            "lower <= estimate <= upper",
        ),
        (lambda: fab.power(np.ones(5), np.zeros((5, 1))), "level is required"),
        (lambda: fab.power(np.ones(4), np.zeros((5, 1)), level=0.9), "shape \\(5,\\)"),
        (
            lambda: fab.power(_interval_sets([[0.0]], 1.0, fab.Grid([[0.0]])), np.zeros((2, 1))),
            "one row per set",
        ),
        (
            lambda: fab.power_exact(lambda x: 3, MODEL.simulate, [[0.0]], n_rep=2),
            "must return ConfidenceSets",
        ),
        (
            lambda: fab.power(np.r_[np.nan, np.ones(4)], np.zeros((5, 1)), level=0.9),
            "finite and nonnegative, got \\[nan\\] at rows \\[0\\]",
        ),
        (
            lambda: fab.power_exact(
                lambda x: _interval_sets(x[:1], 1.0, fab.Grid([[0.0]])),
                MODEL.simulate,
                [[0.0]],
                n_rep=3,
            ),
            "one set per observation, 3, got 1",
        ),
        (
            lambda: fab.power_exact(lambda x: 3, MODEL.simulate, [[0.0]], n_rep=1),
            "at least 2",
        ),
    ],
)
def test_invalid_diagnostic_inputs_raise_naming_the_argument(call, match):
    with pytest.raises((ValueError, TypeError), match=match):
        call()


# Synthetic indicators with a known coverage function, C(θ) = 0.9 − 0.3 θ² on [−1, 1]
def _known(theta):
    return 0.9 - 0.3 * theta[:, 0] ** 2


def test_binned_intervals_hold_the_exact_cell_averages_at_their_nominal_rate():
    # each 95% interval misses its cell's exact average with probability at most 0.05,
    # independently over the cells of one sample; over 10 cells and 20 samples, the 200
    # misses are at most Binomial(200, 0.05), whose 0.999 quantile is 21
    misses = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        theta = rng.uniform(-1, 1, size=(4_000, 1))
        indicators = rng.uniform(size=4_000) < _known(theta)
        bins = _binned(theta, indicators, 10)
        edges = np.concatenate([[-1.0], bins.edges[0], [1.0]])
        # the exact average of C over [a, b] under the uniform θ
        average = 0.9 - 0.1 * (edges[1:] ** 3 - edges[:-1] ** 3) / np.diff(edges)
        misses += int(((average < bins.lower) | (average > bins.upper)).sum())
    assert misses <= stats.binom(200, 0.05).ppf(0.999)


def _misses_bound(m):
    # the bands are 95% percentile bands, point by point; were the m points independent,
    # their misses would be at most Binomial(m, 0.05), whose 0.999 quantile is the bound.
    # The bands' smoothing correlates neighbors, which widens the law of the count but
    # not its mean, so a bias in the classifier, not chance, is what exceeds it
    return stats.binom(m, 0.05).ppf(0.999)


@pytest.mark.slow
def test_the_classifier_recovers_a_known_coverage_function_within_its_bands():
    rng = np.random.default_rng(40)
    theta = rng.uniform(-1, 1, size=(10_000, 1))
    indicators = rng.uniform(size=10_000) < _known(theta)
    grid = np.linspace(-0.9, 0.9, 19)[:, None]
    report = fab.coverage(indicators, theta, grid=grid, level=0.9, rng=41)
    truth = _known(grid)
    misses = ((truth < report.lower) | (truth > report.upper)).sum()
    assert misses <= _misses_bound(len(grid))


@pytest.mark.slow
def test_coverage_over_one_axis_recovers_the_coverage_averaged_over_the_others():
    # C(θ) = 0.9 − 0.3θ₀² on θ uniform on [−1, 1]²: over θ₁ alone it is its average over
    # θ₀, 0.9 − 0.3 E[θ₀²] = 0.8 everywhere
    rng = np.random.default_rng(44)
    theta = rng.uniform(-1, 1, size=(10_000, 2))
    indicators = rng.uniform(size=10_000) < _known(theta)
    grid = np.linspace(-0.9, 0.9, 19)[:, None]
    report = fab.coverage(indicators, theta, grid=grid, level=0.9, axes=[1], rng=45)
    misses = ((report.lower > 0.8) | (report.upper < 0.8)).sum()
    assert misses <= _misses_bound(len(grid))


@pytest.mark.slow
def test_the_regression_recovers_a_known_expected_volume_within_its_bands():
    # volumes 2 + θ² with Gaussian noise: the bands hold V(θ) = 2 + θ² up to the misses
    # that chance allows
    rng = np.random.default_rng(42)
    theta = rng.uniform(-1, 1, size=(10_000, 1))
    volumes = 2 + theta[:, 0] ** 2 + rng.normal(scale=0.5, size=10_000)
    grid = np.linspace(-0.9, 0.9, 19)[:, None]
    report = fab.power(volumes, theta, grid=grid, level=0.9, rng=43)
    truth = 2 + grid[:, 0] ** 2
    misses = ((truth < report.lower) | (truth > report.upper)).sum()
    assert misses <= _misses_bound(len(grid))


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")
def test_coverage_flags_where_credible_regions_of_a_bad_posterior_under_cover():
    # the overconfident, shifted posterior of DECISIONS #30, whose 90% HPD regions cover
    # between 0.11 (θ = −4) and 0.64 (θ = 4) on [−4, 4]: the bands hold that exact
    # coverage, and every point is flagged, as its distance from 0.9, at least 0.26, is
    # well beyond a band's half-width
    bad = MODEL.misspecified_posterior()
    theta, x = _fresh(10_000, 50)
    inside = fab.hpd_indicators(bad, theta, x, fab.Grid.regular([-12, 12], 2401), 0.9)
    grid = np.linspace(-4, 4, 17)[:, None]
    report = fab.coverage(inside, theta, grid=grid, level=0.9, rng=51)
    # the HPD region of N(kx + √v, v/4) is |kx + √v − θ| ≤ z √v / 2, and
    # kX + √v − θ ~ N((k − 1)θ + √v, kv)
    k, v = MODEL.shrinkage, MODEL.variance
    nc = ((k - 1) * grid[:, 0] + np.sqrt(v)) ** 2 / (k * v)
    exact = stats.ncx2(1, nc).cdf(0.25 * v * stats.chi2(1).ppf(0.9) / (k * v))
    misses = ((exact < report.lower) | (exact > report.upper)).sum()
    assert misses <= _misses_bound(len(grid))
    assert (report.upper < 0.9).all()


@pytest.mark.filterwarnings("ignore::fabulous.DiagnosticWarning")  # two refits
@pytest.mark.parametrize("estimate", [fab.coverage, fab.power])
def test_axes_fit_on_those_columns_in_their_order_and_name_them(estimate):
    rng = np.random.default_rng(46)
    theta = rng.uniform(-1, 1, size=(300, 3))
    values = rng.uniform(size=300) < 0.9 if estimate is fab.coverage else theta[:, 0] ** 2
    chosen = estimate(values, theta, level=0.9, n_boot=2, axes=[2, 0], rng=47)
    sliced = estimate(values, theta[:, [2, 0]], level=0.9, n_boot=2, rng=47)
    for name in ("theta", "estimate", "lower", "upper"):
        np.testing.assert_array_equal(getattr(chosen, name), getattr(sliced, name))
    assert chosen.axes == (2, 0)
    assert "(θ3, θ1) = " in chosen.summary()


@pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")  # a small, coarse fit
@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")
def test_coverage_of_sets_over_an_axis_decides_membership_at_the_full_theta():
    rng = np.random.default_rng(48)
    theta = rng.uniform(-1, 1, size=(2_000, 2))
    statistic = fab.Statistic(lambda theta, x: ((x - theta) ** 2).sum(axis=1))
    calibrator = fab.Calibrator(statistic, levels=0.9, estimator=QUICK, random_state=49)
    calibrator.fit(theta, theta + rng.normal(size=theta.shape))
    fresh = rng.uniform(-1, 1, size=(200, 2))
    grid = fab.Grid.regular([[-4, 4], [-4, 4]], 9)
    sets = calibrator.confidence_sets(grid, fresh + rng.normal(size=fresh.shape), 0.9)
    report = fab.coverage(sets, fresh, axes=[1], bins=1, n_boot=0, rng=50)
    assert report.bins.estimate[0] == sets.contains(fresh)[:, 0].mean()
    assert report.theta.shape == (200, 1)


def test_a_report_over_chosen_axes_labels_its_plot_with_those_parameters():
    report = fab.CoverageReport([[0.0], [1.0]], [0.9, 0.7], [0.8, 0.6], [1.0, 0.8], 0.9, axes=[3])
    assert report.plot().get_xlabel() == "θ4"


@pytest.mark.filterwarnings("ignore::fabulous.DiagnosticWarning")  # no refits
def test_a_report_of_one_column_says_whether_it_is_the_whole_parameter():
    theta = np.random.default_rng(51).uniform(-1, 1, size=(200, 2))
    covered = theta[:, 0] < 0.8
    whole = fab.coverage(covered, theta[:, :1], level=0.9, n_boot=0)
    first = fab.coverage(covered, theta, level=0.9, n_boot=0, axes=[0])
    both = fab.coverage(covered, theta, level=0.9, n_boot=0, axes=[0, 1])
    assert "at θ = [" in both.summary()
    for report, name in ((whole, "θ"), (first, "θ1")):
        assert report.plot().get_xlabel() == name
        assert f"at {name} = [" in report.summary()


# Coverage 0.99 on one side of θ = 0 and 0.5 on the other
def _step(n, seed):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-1, 1, size=(n, 1))
    return rng.uniform(size=n) < np.where(theta[:, 0] < 0, 0.99, 0.5), theta


@pytest.mark.parametrize("n", [60, 105])
def test_coverage_of_few_pairs_still_depends_on_theta(n):
    # leaves of 50 leave no split of the 54 or 94 pairs that early stopping trains on
    indicators, theta = _step(n, 70)
    report = fab.coverage(indicators, theta, grid=[[-0.8], [0.8]], level=0.9, rng=71)
    assert report.estimate[0] > 0.9 > report.estimate[1]
    np.testing.assert_array_equal(report.undercovered(), [[0.8]])


def test_fewer_than_30_pairs_give_their_average_with_its_exact_interval_and_a_warning():
    indicators, theta = _step(29, 72)
    hits = indicators.sum()
    with pytest.warns(fab.DiagnosticWarning) as caught:
        report = fab.coverage(indicators, theta, level=0.9, n_boot=5, rng=73)
    assert len(caught) == 1  # no refits, so no warning of few of them
    assert "29 pairs are too few" in str(caught[0].message)
    np.testing.assert_allclose(report.estimate, hits / 29)
    np.testing.assert_allclose(report.lower, stats.beta.ppf(0.025, hits, 30 - hits))
    np.testing.assert_allclose(report.upper, stats.beta.ppf(0.975, hits + 1, 29 - hits))
    with pytest.warns(fab.DiagnosticWarning, match="29 pairs are too few"):
        volume = fab.power(1 + theta[:, 0] ** 2, theta, level=0.9, rng=73)
    np.testing.assert_allclose(volume.estimate, np.mean(1 + theta[:, 0] ** 2))


@pytest.mark.parametrize("covered", [True, False])
def test_the_band_of_pairs_all_covered_or_all_missed_is_the_exact_interval(covered):
    theta = np.linspace(-1, 1, 200)[:, None]
    report = fab.coverage(np.full(200, covered), theta, grid=[[0.0]], level=0.9, n_boot=39, rng=0)
    limit = 0.025 ** (1 / 200)  # the probability of 200 of 200 is 2.5% there
    expected = [limit, 1.0] if covered else [0.0, 1 - limit]
    assert report.estimate == [float(covered)]
    np.testing.assert_allclose([report.lower[0], report.upper[0]], expected)
    assert fab.coverage(np.full(200, covered), theta, level=0.9, n_boot=0).lower is None


@pytest.mark.slow
@pytest.mark.parametrize("n", [60, 100, 500])
def test_few_theta_of_a_valid_method_are_flagged_at_any_number_of_pairs(n):
    # the limit is 5% of θ (issue #207). Over 200 seeds the mean share is at most 0.016
    # (DECISIONS #207), and the mean of 50 seeds has a standard error of about 0.01
    shares = []
    for seed in range(50):
        rng = np.random.default_rng([seed, n])
        theta = rng.uniform(-1, 1, size=(n, 1))
        indicators = rng.uniform(size=n) < 0.9
        report = fab.coverage(indicators, theta, level=0.9, n_boot=39, rng=seed)
        shares.append(len(report.undercovered()) / n)
    assert np.mean(shares) < 0.05


def test_fewer_refits_than_resolve_a_95_percent_band_warn_with_the_least_number():
    # the smallest of B refits has expected probability 1/(B + 1), at most 0.025 from 39
    indicators, theta = _step(40, 74)
    for estimate, values in ((fab.coverage, indicators), (fab.power, theta[:, 0] ** 2)):
        with pytest.warns(fab.DiagnosticWarning, match="n_boot=38 .* at least 39"):
            estimate(values, theta, level=0.9, n_boot=38, rng=75)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            estimate(values, theta, level=0.9, n_boot=39, rng=75)


def test_no_refits_give_the_same_estimate_in_a_report_without_a_band():
    indicators, theta = _step(200, 76)
    options = {"level": 0.9, "rng": 77}
    report = fab.coverage(indicators, theta, n_boot=0, **options)
    banded = fab.coverage(indicators, theta, n_boot=39, **options)
    np.testing.assert_array_equal(report.estimate, banded.estimate)
    assert report.lower is None
    assert report.upper is None
    assert ", no band; test of " in report.summary()
    with pytest.raises(ValueError, match="n_boot > 0"):
        report.undercovered()
    # the cells above θ = 0, which cover 0.5, have exact intervals below the level without any band
    assert {text.get_text() for text in report.plot().get_legend().get_texts()} == {
        "estimate",
        "nominal",
        "below nominal",
        "cell average, 95% interval",
    }
    assert "volume" in fab.power(theta[:, 0] ** 2, theta, n_boot=0, **options).summary()


def test_report_points_outside_the_held_out_theta_warn_with_their_count():
    indicators, theta = _step(200, 78)
    for estimate, values in ((fab.coverage, indicators), (fab.power, theta[:, 0] ** 2)):
        options = {"level": 0.9, "n_boot": 0, "rng": 79}
        with pytest.warns(fab.DiagnosticWarning, match="2 of 3 points"):
            estimate(values, theta, grid=[[0.0], [50.0], [-1e6]], **options)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            estimate(values, theta, grid=np.linspace(-1, 1, 21), **options)
    # pairs at one θ say nothing of any other
    with pytest.warns(fab.DiagnosticWarning, match="1 of 2 points"):
        fab.coverage(indicators, np.zeros((200, 1)), grid=[[0.0], [0.1]], **options)


def test_expected_volumes_and_their_bands_are_not_negative():
    # volumes of 0, and of 1,000 at the edge: the sum of trees overshoots below 0 beside it
    theta = np.random.default_rng(82).uniform(-1, 1, size=(500, 1))
    volumes = np.where(theta[:, 0] > 0.7, 1_000.0, 0.0)
    report = fab.power(volumes, theta, level=0.9, n_boot=39, rng=81)
    assert report.lower.min() >= 0
    grid = fab.Grid.regular([-1, 1], 21)

    def rarely(x):  # the whole grid for one observation of five, and nothing for the others
        mask = np.repeat((np.arange(len(x)) % 5 == 0)[:, None], len(grid), axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", fab.GridWarning)
            return fab.ConfidenceSets(mask[:, None], grid, 0.9)

    exact = fab.power_exact(rarely, MODEL.simulate, [[0.0]], n_rep=5, rng=0)
    np.testing.assert_array_equal(exact.lower, [0.0])


@pytest.mark.parametrize(
    ("report", "values", "match"),
    [
        (fab.CoverageReport, ([0.9, np.nan], [0.8, 0.8], [1, 1]), "estimate .* got \\[nan\\]"),
        (fab.CoverageReport, ([0.9, 0.9], [0.8, np.nan], [1, 1]), "lower .* rows \\[1\\]"),
        (fab.CoverageReport, ([0.9, 0.9], [0.8, 0.8], [1, 1.1]), "upper .* in \\[0, 1\\]"),
        (fab.CoverageReport, ([0.9, 0.9], [0.8, 0.95], [1, 0.9]), "at most upper"),
        (fab.CoverageReport, ([0.9, 0.9], None, [1, 1]), "lower must have shape"),
        (fab.PowerReport, ([2, -1], [1, 0], [3, 1]), "estimate .* nonnegative"),
        (fab.PowerReport, ([2, np.inf], [1, 0], [3, 1]), "estimate .* finite"),
    ],
)
def test_reports_refuse_values_that_their_quantity_cannot_take(report, values, match):
    with pytest.raises(ValueError, match=match):
        report([[0.0], [1.0]], *values, 0.9)


def test_reports_move_rounding_error_beyond_a_limit_to_the_limit():
    report = fab.CoverageReport([[0.0]], [1 + 2e-16], [-1e-17], [1 + 4e-16], 0.9)
    assert (report.estimate[0], report.lower[0], report.upper[0]) == (1, 0, 1)
    assert fab.PowerReport([[0.0]], [-1e-17], None, None, 0.9).estimate[0] == 0
    # as the volumes that `power` is given
    volumes = np.full(40, -1e-17)
    theta = np.linspace(-1, 1, 40)[:, None]
    assert (fab.power(volumes, theta, level=0.9, n_boot=0, rng=0).estimate == 0).all()
    with pytest.raises(ValueError, match=r"estimate .* in \[0, 1\]"):
        fab.CoverageReport([[0.0]], [1 + 1e-12], None, None, 0.9)


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")
def test_a_report_takes_the_names_of_its_grid_and_of_the_axes_of_the_sets_grid():
    rng = np.random.default_rng(82)
    theta = rng.uniform(-1, 1, size=(200, 2))
    options = {"n_boot": 0, "rng": 83}
    mesh = fab.Grid.regular([[-1, 1]] * 2, 3, names=["mass", "age"])
    sets = fab.ConfidenceSets(rng.uniform(size=(200, 1, 9)) < 0.9, mesh, 0.9)
    report = fab.power(sets, theta, axes=[0], grid=fab.Grid([[0.0]], names=["m"]), **options)
    assert report.names == ("m",)
    assert "at m = [0.]" in report.summary()
    assert report.plot().get_xlabel() == "m"
    assert fab.power(sets, theta, axes=[1], grid=[[0.0]], **options).names == ("age",)
    assert "(age, mass) = [" in fab.power(sets, theta, axes=[1, 0], **options).summary()


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")
@pytest.mark.parametrize("kind", [fab.CoverageReport, fab.PowerReport])
def test_a_report_pickled_without_names_is_read_as_one_without(kind):
    # as a pickle of 0.6.0, whose reports had no names
    report = kind([[0.0], [1.0]], [0.9, 0.7], [0.8, 0.6], [1.0, 0.8], 0.9)
    old = kind.__new__(kind)
    old.__dict__.update((key, value) for key, value in vars(report).items() if key != "names")
    assert repr(old) == repr(report)
    assert old.plot().get_xlabel() == report.plot().get_xlabel()


def test_a_report_of_sets_takes_the_names_of_their_grid():
    calibrator, _ = _calibrator()
    theta, x = _fresh(50, 90)
    grid = fab.Grid([[-4.0], [0.0], [4.0]], names=["mu"])
    sets = calibrator.confidence_sets(grid, x, 0.9)
    assert fab.coverage(sets, theta, n_boot=0, rng=0).names == ("mu",)
    for exact in (fab.coverage_exact, fab.power_exact):
        report = exact(
            lambda x: calibrator.confidence_sets(grid, x, 0.9),
            MODEL.simulate,
            [[0.0]],
            n_rep=5,
            rng=0,
        )
        assert report.names == ("mu",)


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")
@pytest.mark.parametrize("estimate", [fab.coverage, fab.power])
def test_theta_of_more_columns_than_the_named_grid_of_the_sets_is_refused(estimate):
    mesh = fab.Grid.regular([[-1, 1]] * 2, 3, names=["mass", "age"])
    sets = fab.ConfidenceSets(np.ones((100, 1, 9), bool), mesh, 0.9)
    with pytest.raises(ValueError, match="theta must have shape \\(n, 2\\)"):
        estimate(sets, np.zeros((100, 3)), n_boot=0, rng=0)


def test_exact_intervals_at_theta_and_nuisance_hold_the_exact_coverage_of_the_on_off_law():
    # each interval holds the exact coverage P(Λ_θ ≤ ĉ(θ) ∣ θ, ν) with probability at least
    # 0.95, so the number that do is refuted by a binomial test at 0.001
    calibrator, _ = _nuisance_calibrator()
    low, high = ON_OFF.nuisance_range
    points = fab.Grid.regular([[0.25, 4.75], [low, high]], [10, 5])
    report = fab.coverage_exact(calibrator, ON_OFF.simulate, points, n_rep=500, rng=3)
    law = ON_OFF.law(points.points, statistic="fixed_background")
    exact = law.cdf(calibrator.critical_values(points.points[:, :1], 0.9))
    inside = (report.lower <= exact) & (exact <= report.upper)
    assert np.ptp(exact) > 0.05  # so an estimate that ignores ν would not pass
    assert stats.binomtest(int(inside.sum()), 50, 0.95, alternative="less").pvalue > 1e-3


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")
def test_points_with_a_nuisance_give_the_results_of_a_simulator_wrapped_at_each_nuisance():
    calibrator, _ = _nuisance_calibrator()
    theta = np.array([[0.5], [2.5], [4.5]])
    points = np.vstack([np.hstack([theta, np.full_like(theta, nu)]) for nu in (0.6, 1.4)])
    grid = fab.Grid.regular([0, 5], 51)

    def sets(x):
        return calibrator.confidence_sets(grid, x, 0.9)

    def membership(x):
        return lambda theta: calibrator.contains(theta, x, 0.9)

    options = {"n_rep": 40, "level": 0.9}
    for exact, methods in (
        (fab.coverage_exact, (sets, membership, calibrator)),
        (fab.power_exact, (sets,)),
    ):
        rng = np.random.default_rng(4)
        wrapped = [
            exact(
                sets,
                lambda theta, rng, nu=nu: ON_OFF.simulate(
                    np.hstack([theta, np.full_like(theta, nu)]), rng=rng
                ),
                theta,
                rng=rng,
                **options,
            ).estimate
            for nu in (0.6, 1.4)
        ]
        assert not np.array_equal(*wrapped)
        for method in methods:
            report = exact(method, ON_OFF.simulate, points, theta_dim=1, rng=4, **options)
            np.testing.assert_array_equal(report.estimate, np.concatenate(wrapped))
            np.testing.assert_array_equal(report.theta, points)


def test_a_calibrator_as_the_method_uses_its_level_and_its_parameters_of_interest():
    calibrator, _ = _calibrator()
    theta = [[0.0], [1.0]]
    report = fab.coverage_exact(calibrator, MODEL.simulate, theta, n_rep=50, level=0.68, rng=0)
    assert report.level == 0.68
    calibrator, parameters = _nuisance_calibrator()
    with warnings.catch_warnings():
        # a point of the calibration, at which every x is new, is no reuse of data
        warnings.simplefilter("error", fab.DataReuseWarning)
        report = fab.coverage_exact(calibrator, ON_OFF.simulate, parameters[:1], n_rep=50, rng=0)
    assert report.level == 0.9
    assert report.theta.shape == (1, 2)


def test_coverage_exact_gives_a_randomized_statistic_its_own_rng():
    theta = MODEL.prior.sample(500, rng=0)
    calibrator = fab.Calibrator(
        fab.Waldo(MODEL.posterior, n_samples=5), method="marginal_conformal", levels=0.9
    ).fit(theta, MODEL.simulate(theta, rng=1))
    points = np.linspace(-2, 2, 20)[:, None]
    report = fab.coverage_exact(calibrator, MODEL.simulate, points, n_rep=50, rng=3)
    rng = np.random.default_rng(3)
    repeated = np.repeat(points, 50, axis=0)
    inside = calibrator.contains(repeated, MODEL.simulate(repeated, rng=rng), rng=rng)
    np.testing.assert_array_equal(report.estimate, inside.reshape(20, 50).mean(axis=1))


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # grids of a few points
@pytest.mark.parametrize("exact", [fab.coverage_exact, fab.power_exact])
def test_exact_diagnostics_say_which_columns_of_theta_the_sets_are_of(exact):
    def method(x):
        grid = fab.Grid.regular([[-1, 1]] * 2, 3)
        return fab.ConfidenceSets(np.ones((len(x), 1, 9), bool), grid, 0.9)

    def simulate(theta, rng):
        return theta

    with pytest.raises(ValueError, match=r"the sets have 2; .* pass theta_dim=2"):
        exact(method, simulate, np.zeros((1, 3)), n_rep=2)
    with pytest.raises(ValueError, match=r"theta must have shape \(k, 2\)") as error:
        exact(method, simulate, np.zeros((1, 1)), n_rep=2)
    assert "theta_dim" not in str(error.value)


def test_points_with_too_few_columns_for_a_calibrator_are_not_told_of_theta_dim():
    theta = np.random.default_rng(0).normal(size=(200, 2))
    calibrator = fab.Calibrator(
        fab.Statistic(lambda theta, x: ((x - theta) ** 2).sum(axis=1)),
        method="marginal_conformal",
        levels=0.9,
    ).fit(theta, theta)
    for theta_dim in (None, 2):
        with pytest.raises(ValueError, match=r"theta must have shape \(k, 2\)") as error:
            fab.coverage_exact(calibrator, None, [[0.0]], n_rep=2, theta_dim=theta_dim)
        assert "theta_dim" not in str(error.value)


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # a one-point grid
def test_an_exact_report_names_the_worst_theta_and_nuisance():
    def simulate(parameters, rng):
        return rng.normal(size=(len(parameters), 1))

    def method(name):
        grid = fab.Grid([[0.0]], names=[name] if name else None)
        return lambda x: fab.ConfidenceSets(np.ones((len(x), 1, 1), bool), grid, 0.9)

    points = [[1.0, 2.0]]
    named = fab.Grid(points, names=["mass", "noise"])
    frame = pd.DataFrame(points, columns=["mass", "noise"])
    options = {"n_rep": 2, "theta_dim": 1, "rng": 0}
    for given, name, expected in (
        (points, None, ("θ", "ν")),
        (points, "mass", ("mass", "ν")),
        (points, "ν", ("θ", "ν")),  # a name that is the symbol of the nuisance
        (named, "m", ("mass", "noise")),
        (frame, None, ("mass", "noise")),
        (frame, "mass", ("mass", "noise")),
        (frame, "m", ("m", "noise")),
        (pd.DataFrame(points, columns=["a", "a"]), None, ("θ", "ν")),
    ):
        report = fab.power_exact(method(name), simulate, given, **options)
        assert report.names == expected
        assert f"({', '.join(expected)}) = [1. 2.]" in report.summary()
    ones = fab.coverage_exact(
        lambda x: lambda theta: np.ones(len(theta), bool),
        simulate,
        [[1.0, 2.0, 3.0, 4.0]],
        n_rep=2,
        level=0.9,
        theta_dim=2,
        rng=0,
    )
    assert ones.names == ("θ1", "θ2", "ν1", "ν2")


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (
            lambda run: fab.coverage_exact(_calibrator()[0], run, [[1.0]], n_rep=2),
            "level is required",
        ),
        (
            lambda run: fab.coverage_exact(_calibrator()[0], run, [[1.0, 1.0]], n_rep=2, level=0.9),
            "pass theta_dim=1",
        ),
        (
            lambda run: fab.coverage_exact(_calibrator()[0], run, [[1.0]], n_rep=2, level=0.5),
            "0.5 was not fitted",
        ),
        (
            lambda run: fab.coverage_exact(
                _calibrator()[0], run, [[1.0]], n_rep=2, level=0.9, theta_dim=2
            ),
            "theta_dim must be at most 1",
        ),
        (
            lambda run: fab.coverage_exact(
                fab.Calibrator(method="marginal_conformal").fit_statistics([[0.0], [1.0]], [1, 2]),
                run,
                [[1.0]],
                n_rep=2,
                level=0.9,
            ),
            "coverage_exact evaluates the statistic, and this calibrator has none",
        ),
        (
            lambda run: fab.power_exact(_calibrator()[0], run, [[1.0]], n_rep=2),
            r"confidence_sets\(grid, x, level\)",
        ),
    ],
)
def test_exact_diagnostics_refuse_a_calibrator_that_does_not_fit_before_they_simulate(call, match):
    def simulate(theta, rng):
        raise AssertionError("the simulator ran")

    with pytest.raises((ValueError, TypeError), match=match):
        call(simulate)
