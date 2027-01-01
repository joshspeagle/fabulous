"""The test of local coverage and the simultaneous band of expected coverage."""

import copy
import pickle

import numpy as np
import pytest
from scipy import stats

import fabulous as fab
from fabulous.diagnostics._local import _cell_counts, _smallest_pvalue


def _pvalue(rng, theta, coverage, level):
    covered = rng.uniform(size=len(theta)) < coverage
    return _smallest_pvalue(_cell_counts(theta, covered, level), level)


@pytest.mark.slow
@pytest.mark.parametrize("p", [1, 2, 5])
@pytest.mark.parametrize("level", [0.68, 0.95])
def test_a_method_of_exact_coverage_is_rejected_at_most_at_the_level(p, level):
    seeds, sizes = 1_000, (200, 1_000, 10_000)
    # a valid test exceeds this at any of the 18 settings with probability at most 1%
    most = stats.binom.isf(0.01 / 18, seeds, 0.05)
    for n in sizes:
        rejected = 0
        for seed in range(seeds):
            rng = np.random.default_rng([seed, n, p])
            rejected += _pvalue(rng, rng.uniform(size=(n, p)), level, level) < 0.05
        assert rejected <= most, n


@pytest.mark.slow
@pytest.mark.parametrize("p", [1, 5])
def test_a_dip_on_a_tenth_of_a_parameters_range_is_found_as_often_as_the_docs_say(p):
    # a dip from 0.9 to 0.8 at a random place of the last parameter, as the theory page states
    stated = {1: {1_000: 0.39, 2_000: 0.70}, 5: {1_000: 0.24, 2_000: 0.56}}[p]
    seeds = 500
    for n, power in stated.items():
        found = 0
        for seed in range(seeds):
            rng = np.random.default_rng([seed, n, p, 1])
            theta, start = rng.uniform(size=(n, p)), rng.uniform(0, 0.9)
            dip = (theta[:, -1] >= start) & (theta[:, -1] < start + 0.1)
            found += _pvalue(rng, theta, np.where(dip, 0.8, 0.9), 0.9) < 0.05
        # three standard errors of the estimate, and half a unit of the stated percentage
        assert abs(found / seeds - power) < 3 * np.sqrt(0.25 / seeds) + 0.005


@pytest.mark.parametrize("p", [1, 2, 5])
@pytest.mark.parametrize("level", [0.3, 0.68, 0.9, 0.99])
def test_the_smallest_cells_can_find_three_times_the_nominal_miss_rate(p, level):
    rng = np.random.default_rng(p)
    cells = []
    for n in (500, 10_000, 40_000):
        size, _ = _cell_counts(rng.uniform(size=(n, p)), rng.uniform(size=n) < level, level)
        cells.append(len(size))
        if len(size) > 1:
            hits = np.arange(size.min() + 1)
            rejects = len(size) * stats.binom.cdf(hits, size.min(), level) < 0.05
            low = max(1 - 3 * (1 - level), 0)
            assert stats.binom.pmf(hits, size.min(), low)[rejects].sum() >= 0.5
    # and so many pairs give many cells in any number of parameters
    assert 1 <= cells[0] < cells[1] < cells[2]


def test_the_cells_are_halves_of_each_parameter_and_of_both_in_turn_at_every_scale():
    # on an 8 by 8 mesh, where only the quadrant of small values is not covered
    theta = np.stack(np.meshgrid(np.arange(8.0), np.arange(8.0)), axis=-1).reshape(-1, 2)
    size, hits = _cell_counts(theta, ~(theta < 4).all(axis=1), 0.5)
    halves, quarters = [16, 32], [8, 8, 16, 16]
    assert size.tolist() == [64] + 3 * ([32] * 2 + [16] * 4)
    assert hits.tolist() == [48] + 2 * (halves + quarters) + halves + [0, 16, 16, 16]


def test_pairs_of_equal_theta_share_a_cell_and_a_cell_of_one_value_is_counted_once():
    theta = np.repeat([0.0, 1.0, 2.0], [500, 300, 200])[:, None]
    covered = np.ones(1_000, dtype=bool)
    # 0 and {1, 2}, then 1 and 2
    assert _cell_counts(theta, covered, 0.5)[0].tolist() == [1_000, 500, 500, 300, 200]
    assert _cell_counts(0 * theta, covered, 0.5)[0].tolist() == [1_000]


def test_few_pairs_test_average_coverage_and_the_summary_says_so():
    theta = np.linspace(0, 1, 40)[:, None]
    covered = np.arange(40) >= 5
    report = fab.coverage(covered, theta, level=0.95, n_boot=0, rng=0)
    assert report.pvalue() == stats.binom.cdf(35, 40, 0.95)
    assert report.summary().endswith("no band; test of average coverage ≥ nominal: p = 0.048")


def test_the_pvalue_is_small_for_a_dip_that_average_coverage_hides():
    rng = np.random.default_rng(0)
    theta = rng.uniform(size=(4_000, 3))
    covered = rng.uniform(size=4_000) < np.where(theta[:, 2] > 0.9, 0.7, 0.95)
    assert covered.mean() > 0.9
    report = fab.coverage(covered, theta, level=0.9, n_boot=0, rng=0)
    assert report.pvalue() < 1e-4
    cells = len(report._counts[0])
    assert report.summary().endswith(f"; test of coverage ≥ nominal in {cells} cells: p < 0.0001")
    # over the parameters that it is averaged over, the dip does not show
    assert fab.coverage(covered, theta, level=0.9, n_boot=0, axes=[0], rng=0).pvalue() > 0.05


def test_the_pvalue_of_exact_coverage_corrects_for_the_number_of_theta():
    model = fab.examples.GaussianMean()

    def interval(half):  # of coverage 2Φ(half) − 1 at every θ
        return lambda x: lambda theta: np.abs(x - theta)[:, 0] <= half * model.sigma

    options = {"n_rep": 500, "level": 0.9, "rng": 0}
    points = [[-1.0], [0.0], [1.0]]
    report = fab.coverage_exact(interval(1.5), model.simulate, points, **options)
    hits = np.rint(500 * report.estimate)
    assert report.pvalue() == min(1, 3 * stats.binom.cdf(hits, 500, 0.9).min())
    assert "; test of coverage ≥ nominal at each θ: p " in report.summary()
    assert fab.coverage_exact(interval(1.8), model.simulate, points, **options).pvalue() == 1


def test_a_copied_report_keeps_its_test_and_one_without_the_counts_says_what_to_do():
    rng = np.random.default_rng(0)
    theta = rng.uniform(size=(500, 1))
    report = fab.coverage(rng.uniform(size=500) < 0.9, theta, level=0.9, n_boot=0, rng=0)
    for same in (pickle.loads(pickle.dumps(report)), copy.deepcopy(report)):
        assert same.pvalue() == report.pvalue()
        assert same.summary() == report.summary()
    # as a pickle of 0.7.0, whose reports had no counts
    old = fab.CoverageReport.__new__(fab.CoverageReport)
    old.__dict__.update((key, value) for key, value in vars(report).items() if key != "_counts")
    for without in (old, fab.CoverageReport([[0.0]], [0.9], None, None, 0.9)):
        with pytest.raises(ValueError, match=r"built from its values or saved .* before 0\.8"):
            without.pvalue()
        assert without.summary().endswith("no band")


def test_the_band_of_expected_coverage_holds_at_all_levels_at_once_for_sets_not_nested():
    rng, n, levels = np.random.default_rng(0), 1_000, np.linspace(0.4, 0.6, 20)
    missed = 0
    for _ in range(1_000):
        estimate = rng.binomial(n, levels) / n
        report = fab.ExpectedCoverageReport(levels, estimate, estimate, estimate, n)
        lower, upper = report.band()
        assert (lower < estimate).all()
        assert (estimate < upper).all()
        missed += ((lower > levels) | (upper < levels)).any()
    assert missed <= stats.binom.isf(0.01, 1_000, 0.05)


def test_the_band_at_one_level_is_its_interval():
    report = fab.expected_coverage(np.arange(500) < 440, np.zeros((500, 1)), levels=0.9)
    np.testing.assert_array_equal(report.band(), [report.lower, report.upper])
