"""The coverage diagnostics (spec §10, test-plan §3 and §4)."""

import functools
import warnings

import numpy as np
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
        fab.coverage(sets, mixed, n_boot=2, rng=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", fab.DataReuseWarning)
        fab.coverage(sets, fresh, n_boot=2, rng=0)


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")
def test_indicators_of_sets_are_decided_at_the_true_theta_not_its_nearest_grid_point():
    calibrator, _ = _calibrator()
    theta, x = _fresh(300, 20)
    grid = fab.Grid([[-4.0], [0.0], [4.0]])  # far from most θ, so snapping would differ
    sets = calibrator.confidence_sets(grid, x, 0.9)
    report = fab.coverage(sets, theta, grid=[[0.0]], bins=1, n_boot=2, rng=0)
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
    report = fab.coverage(indicators, np.zeros((n, 1)), level=0.9, bins=1, n_boot=2, rng=0)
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


def test_coverage_fits_samples_too_small_for_early_stopping():
    # a held-out tenth of 8 indicators cannot hold two of each class
    theta = np.linspace(-1, 1, 8)[:, None]
    report = fab.coverage(np.arange(8) % 2 == 0, theta, level=0.9, n_boot=5, rng=0)
    assert np.isfinite(report.estimate).all()


def test_binned_cells_stay_within_the_requested_count_in_several_dimensions():
    rng = np.random.default_rng(0)
    theta = rng.uniform(size=(400, 3))
    bins = _binned(theta, rng.uniform(size=400) < 0.9, 10)
    assert len(bins.size) == 8  # ⌊10^(1/3)⌋ = 2 per axis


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
            fab.coverage(sets, theta[:7], n_boot=2, rng=0)


def test_the_estimate_is_the_fit_to_the_pairs_themselves():
    # ten pairs are too few for a split or for early stopping, so a fit by squared error
    # is the mean of the volumes it is given
    volumes = np.random.default_rng(0).exponential(size=10)
    report = fab.power(volumes, np.zeros((10, 1)), grid=[[0.0]], level=0.9, n_boot=2, rng=1)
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
        report = fab.power(sets, mixed, level=0.68, n_boot=2, rng=0)
    # the volumes of sets at that level alone: those of a column of several levels may
    # differ in the last bit, as a matrix product's rounding depends on its shape
    alone = calibrator.confidence_sets(fab.Grid.regular([-5, 5], 201), x, 0.68)
    expected = fab.power(alone.volume[:, 0], mixed, level=0.68, n_boot=2, rng=0)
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
        fab.power(sets, np.zeros((5, 3)), n_boot=2, rng=0)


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
            "ConfidenceSets or a membership",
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
    report = fab.coverage(sets, fresh, axes=[1], bins=1, n_boot=2, rng=50)
    assert report.bins.estimate[0] == sets.contains(fresh)[:, 0].mean()
    assert report.theta.shape == (200, 1)


def test_a_report_over_chosen_axes_labels_its_plot_with_those_parameters():
    report = fab.CoverageReport([[0.0], [1.0]], [0.9, 0.7], [0.8, 0.6], [1.0, 0.8], 0.9, axes=[3])
    assert report.plot().get_xlabel() == "θ4"
