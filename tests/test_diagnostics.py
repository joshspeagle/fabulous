"""The coverage diagnostics (spec §10, test-plan §3 and §4)."""

import functools
import warnings

import numpy as np
import pytest
from scipy import stats

import fabulous as fab
from fabulous._arrays import row_hashes

MODEL = fab.examples.GaussianMean()
STATISTIC = fab.Waldo.from_moments(MODEL.posterior.mean, MODEL.posterior.cov)


@functools.cache
def _calibrator():
    theta = MODEL.prior.sample(5_000, rng=0)
    calibrator = fab.Calibrator(STATISTIC, levels=[0.68, 0.9])
    return calibrator.fit(theta, MODEL.simulate(theta, rng=1), rng=2), theta


def _fresh(n, seed):
    theta = MODEL.prior.sample(n, rng=seed)
    return theta, MODEL.simulate(theta, rng=seed + 1)


def test_row_hashes_match_equal_rows_and_differ_between_distinct_ones():
    rows = np.array([[0.0, 1.0], [-0.0, 1.0], [1.0, 0.0], [0.0, 1.0 + 1e-15]])
    h = row_hashes(rows)
    assert h[0] == h[1]
    assert len(np.unique(h[[0, 2, 3]])) == 3


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # a three-point grid
def test_data_reuse_warns_with_the_count_for_any_shared_row_and_not_otherwise():
    calibrator, theta = _calibrator()
    fresh, x = _fresh(50, 10)
    mixed = np.vstack([fresh[:45], theta[:5]])
    sets = calibrator.confidence_sets(x, [[-4.0], [0.0], [4.0]], 0.9)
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
    sets = calibrator.confidence_sets(x, grid, 0.9)
    report = fab.coverage(sets, theta, grid=[[0.0]], bins=1, n_boot=2, rng=0)
    expected = calibrator.confidence_sets(x, grid, 0.9).contains(theta)[:, 0]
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


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # a one-point grid
def test_coverage_exact_decides_membership_of_sets_at_the_true_theta():
    calibrator, _ = _calibrator()
    rng = np.random.default_rng(0)
    report = fab.coverage_exact(
        lambda x: calibrator.confidence_sets(x, [[0.0]], [0.68, 0.9]),
        MODEL.simulate,
        [[0.0], [1.0]],
        n_rep=200,
        level=0.68,
        rng=rng,
    )
    theta = np.repeat([[0.0], [1.0]], 200, axis=0)
    x = MODEL.simulate(theta, rng=np.random.default_rng(0))
    cutoffs = calibrator.critical_values(theta, 0.68)
    expected = (STATISTIC.paired(x, theta) <= cutoffs).reshape(2, -1)
    np.testing.assert_array_equal(report.estimate, expected.mean(axis=1))
    assert report.level == 0.68


def test_hpd_indicators_match_the_gaussian_posterior_interval():
    # the exact posterior N(kx, v): its HPD region at 0.9 is kx ± z₀.₉₅ √v
    theta, x = _fresh(400, 30)
    grid = fab.Grid.regular([-12, 12], 4801)
    inside = fab.hpd_indicators(MODEL.posterior, x, theta, grid, 0.9)
    distance = np.abs(MODEL.shrinkage * x - theta)[:, 0] / np.sqrt(MODEL.variance)
    clear = np.abs(distance - stats.norm.ppf(0.95)) > 0.01  # off the grid's resolution
    np.testing.assert_array_equal(inside[clear], distance[clear] <= stats.norm.ppf(0.95))


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: fab.coverage(np.ones(5, bool), np.zeros((5, 1))), "level is required"),
        (lambda: fab.coverage(np.ones(4, bool), np.zeros((5, 1)), level=0.9), "shape \\(5,\\)"),
        (lambda: fab.coverage(np.ones(5), np.zeros((5, 1)), level=0.9), "bool"),
        (
            lambda: fab.coverage(np.ones(5, bool), np.zeros((5, 1)), grid=[[0, 0]], level=0.9),
            "dimension 1",
        ),
        (lambda: fab.CoverageReport([[0.0]], [1, 2], [0], [1], 0.9), "estimate"),
        (lambda: fab.CoverageReport([[0.0]], [1], [0], [1], 0.9).undercovered(-1), "tol"),
        (
            lambda: fab.coverage_exact(lambda x: 3, MODEL.simulate, [[0.0]], n_rep=2),
            "ConfidenceSets or a membership",
        ),
    ],
)
def test_invalid_diagnostic_inputs_raise_naming_the_argument(call, match):
    with pytest.raises((ValueError, TypeError), match=match):
        call()


# Synthetic indicators with a known coverage function, C(θ) = 0.9 − 0.3 θ² on [−1, 1]
def _known(theta):
    return 0.9 - 0.3 * theta[:, 0] ** 2


@pytest.mark.slow
def test_binned_intervals_hold_the_exact_cell_averages_at_their_nominal_rate():
    # each 95% interval misses its cell's exact average with probability at most 0.05,
    # independently over the cells of one sample; over 10 cells and 20 samples, the 200
    # misses are at most Binomial(200, 0.05), whose 0.999 quantile is 21
    misses = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        theta = rng.uniform(-1, 1, size=(4_000, 1))
        indicators = rng.uniform(size=4_000) < _known(theta)
        bins = fab.coverage(indicators, theta, grid=[[0.0]], level=0.9, n_boot=1, rng=seed).bins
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
@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")
def test_coverage_flags_where_credible_regions_of_a_bad_posterior_under_cover():
    # the overconfident, shifted posterior of DECISIONS #30, whose 90% HPD regions cover
    # between 0.11 (θ = −4) and 0.64 (θ = 4) on [−4, 4]: the bands hold that exact
    # coverage, and every point is flagged, as its distance from 0.9, at least 0.26, is
    # well beyond a band's half-width
    bad = MODEL.misspecified_posterior()
    theta, x = _fresh(10_000, 50)
    inside = fab.hpd_indicators(bad, x, theta, fab.Grid.regular([-12, 12], 2401), 0.9)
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
