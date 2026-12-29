"""The exact local coverage of fitted calibrators (test-plan §4), computed by
`tests/exact_coverage.py` over five seeds at each size."""

import warnings

import numpy as np
import pytest
from scipy import stats

import fabulous as fab
from tests.exact_coverage import (
    EXPECTED_FAILURES,
    HARD,
    LEVELS,
    RECORDED,
    SEEDS,
    SIZES,
    UNDECIDED,
    coverage,
)


def worst_deficit(name, method, n):
    # the nominal level minus the minimum coverage over the grid, per seed: (5, 3)
    return np.array([LEVELS - coverage(name, method, n, seed)[0].min(axis=0) for seed in SEEDS])


def mean_bias(name, method, n):
    # coverage averaged over the proposal r(θ), minus the nominal level, per seed: (5, 3)
    runs = (coverage(name, method, n, seed) for seed in SEEDS)
    return np.array([weights @ covered - LEVELS for covered, weights in runs])


def group(name, method):
    # pytest-xdist's loadgroup runs one group's tests on one worker, so each fit that
    # coverage() caches per process is made once
    return pytest.mark.xdist_group(f"{name}-{method}")


def case(name, method, *values):
    return pytest.param(name, *values, marks=group(name, method))


def hard_levels(method):
    # a "quantile_conformal" fit costs five of "quantile" at each level, so it is tested at
    # one level
    return (0.9,) if method == "quantile_conformal" else tuple(LEVELS.tolist())


def hard_case(name, method, level):
    marks = [group(name, method)]
    reason = EXPECTED_FAILURES.get((name, method, level))
    if reason is not None:
        marks.append(pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason))
    return pytest.param(name, method, level, marks=marks)


CONTINUOUS = ("gaussian", "heteroscedastic", "heteroscedastic_2d")
METHODS = ("quantile", "pvalue", "quantile_conformal")
CASES = [case(name, method, method) for name in (*CONTINUOUS, "counting") for method in METHODS]
HARD_CASES = [
    hard_case(name, method, level)
    for name in HARD
    for method in METHODS
    for level in hard_levels(method)
    if (name, method, level) not in UNDECIDED
]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("name", "method"), [param for param in CASES if param.values[0] in CONTINUOUS]
)
def test_the_worst_local_deficit_shrinks_as_the_calibration_set_grows(name, method):
    # consistency (spec §2.2): the local error's standard deviation falls as 1/√n, here
    # by a factor 5 from 2,000 to 50,000 pairs, well beyond the seeds' spread. Not for
    # a discrete statistic, whose worst deficit is the mass of one atom left outside the
    # set, set by the atoms rather than by the estimation error (DECISIONS #87)
    smallest, largest = (
        worst_deficit(name, method, SIZES[0]),
        worst_deficit(name, method, SIZES[-1]),
    )
    assert (largest.mean(axis=0) < smallest.mean(axis=0)).all()


@pytest.mark.slow
@pytest.mark.parametrize(("name", "method"), CASES)
def test_the_worst_local_deficit_does_not_regress_from_its_recorded_value(name, method):
    mean, sd = (np.array(values) for values in RECORDED[name, method])
    assert (worst_deficit(name, method, 10_000).mean(axis=0) <= mean + 3 * sd).all()


@pytest.mark.slow
@pytest.mark.parametrize(("name", "method", "level"), HARD_CASES)
def test_the_worst_local_deficit_on_a_hard_case_is_within_that_of_a_smooth_scale(
    name, method, level
):
    # On "heteroscedastic", as on "scale", "step" and "edge", Λ_θ ~ s(θ)² χ²₁, where the
    # coverage of a cutoff c depends on c/s(θ)² alone; its s is smooth and varies by a
    # factor 4.3. The method's deficit there is what 10,000 pairs cost it when the law is
    # easy to follow, so a larger one is due to what makes the case hard. The same bound
    # holds for "infinite", whose atom raises a correct set's coverage to 1 at 0.9 and
    # 0.95, and for "nuisance", where a discrete statistic and a maximum over ν raise it
    levels = hard_levels(method)
    k = levels.index(level)
    runs = (coverage(name, method, 10_000, seed, levels=levels) for seed in SEEDS)
    deficits = [level - covered[:, k].min() for covered, _ in runs]
    mean, sd = (
        values[LEVELS.tolist().index(level)] for values in RECORDED["heteroscedastic", method]
    )
    assert np.mean(deficits) <= mean + 3 * sd


@pytest.mark.slow
@pytest.mark.parametrize("name", [case(name, "quantile") for name in CONTINUOUS])
def test_quantile_coverage_averaged_over_the_proposal_is_nominal(name):
    # The pinball loss's first-order condition puts a fraction 1 − α of the calibration
    # statistics below a fitted quantile, so averaged over r(θ) the coverage differs
    # from 1 − α by the sampling error of that fraction, standard deviation
    # √(α(1 − α)/n), plus an overfitting bias of lower order in n, smallest at n = 50,000.
    # A classifier's calibration holds on average over cutoffs, not at a fixed level, so
    # "pvalue" has no such property and is recorded in e3 instead (DECISIONS #23).
    n = SIZES[-1]
    tolerance = 3 * np.sqrt(LEVELS * (1 - LEVELS) / n)
    assert (np.abs(mean_bias(name, "quantile", n)) <= tolerance).all()


@pytest.mark.slow
@group("counting", "quantile")
def test_discrete_quantile_coverage_averaged_over_the_proposal_is_at_least_nominal():
    # with a discrete statistic a non-randomized test covers at least 1 − α (spec §7.2)
    n = SIZES[-1]
    tolerance = 3 * np.sqrt(LEVELS * (1 - LEVELS) / n)
    assert (mean_bias("counting", "quantile", n) >= -tolerance).all()


@pytest.mark.slow
@pytest.mark.parametrize(
    "name", [case(name, "quantile_conformal") for name in (*CONTINUOUS, "counting")]
)
@pytest.mark.parametrize("n", SIZES)
def test_quantile_conformal_coverage_averaged_over_the_proposal_meets_the_cv_plus_bound(name, n):
    # CV+ covers at least 1 − 2α − √(2/n) on average over calibration sets and r(θ), for
    # any learner that treats its pairs symmetrically (Barber et al. 2021, Theorem 4 and
    # Appendix A, spec §7.2.1); the mean over five seeds is held to it within three
    # standard errors of that mean
    bias = mean_bias(name, "quantile_conformal", n)
    bound = -(1 - LEVELS) - np.sqrt(2 / n)
    assert (bias.mean(axis=0) >= bound - 3 * bias.std(axis=0, ddof=1) / np.sqrt(len(bias))).all()


# Spec §2.3 on Heteroscedastic(1), whose proposal is uniform on [−5, 5]: coverage over a
# region of θ is the mean of the exact law's cdf over 20,000 midpoints of that region,
# whose quadrature error is far below the Monte Carlo error of 200 calibration draws
DRAWS = 200
MIDPOINTS = (np.arange(20_000)[:, None] + 0.5) / 20_000 * 10 - 5


def _conformal_draws(method, n):
    # per draw: each cell's coverage, its expectation k/(n_c + 1) given the cell's n_c
    # pairs, and its standard deviation, that of the k-th of n_c uniform order statistics
    model = fab.examples.Heteroscedastic(1)
    law = model.law(MIDPOINTS)
    rows = []
    for seed in range(DRAWS):
        rng = np.random.default_rng([seed, n])
        theta = model.prior.sample(n, rng=rng)
        t = model.evaluate(theta, model.simulate(theta, rng=rng))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", fab.CalibrationWarning)
            calibrator = fab.Calibrator(
                method=method, levels=LEVELS, random_state=rng
            ).fit_statistics(theta, t)
            cutoffs = calibrator.critical_values(MIDPOINTS, LEVELS)
        covered = np.column_stack([law.cdf(cutoffs[:, j]) for j in range(len(LEVELS))])
        if method == "marginal_conformal":
            cells, sizes = np.zeros(len(MIDPOINTS), np.intp), np.array([n])
        else:
            fitted = calibrator._method
            cells = fitted.cell_of[fitted.tree.apply(MIDPOINTS)]
            sizes = np.array([len(upper) for _, upper in fitted.edges])
        coverage = np.stack([covered[cells == cell].mean(axis=0) for cell in range(len(sizes))])
        ranks = np.ceil(np.round((sizes[:, None] + 1) * LEVELS, 9))
        expected = ranks / (sizes[:, None] + 1)
        sd = np.sqrt(expected * (1 - expected) / (sizes[:, None] + 2))
        rows.append((coverage, expected, sd))
    return rows


@pytest.mark.slow
def test_split_conformal_covers_marginally_between_its_two_bounds():
    # 1 − α ≤ E[C] ≤ 1 − α + 1/(n + 1) over calibration draws (spec §2.3), each bound
    # within three Monte Carlo standard errors of the mean over 200 draws
    n = 200
    coverage = np.array([cells[0][0] for cells in _conformal_draws("marginal_conformal", n)])
    margin = 3 * coverage.std(axis=0, ddof=1) / np.sqrt(DRAWS)
    assert (coverage.mean(axis=0) >= LEVELS - margin).all()
    assert (coverage.mean(axis=0) <= LEVELS + 1 / (n + 1) + margin).all()


@pytest.mark.slow
def test_partition_conformal_covers_within_every_cell():
    # given the tree, a cell's coverage is the k-th of n_c uniform order statistics, so
    # its standardized error has mean 0 and variance 1: pooled over the draws, in the
    # leftmost cell, the rightmost and all cells, the mean is within 3/√(count) of 0
    rows = _conformal_draws("partition", 4_000)
    z = [(coverage - expected) / sd for coverage, expected, sd in rows]
    assert min(len(cells) for cells in z) > 1  # the tree splits the proposal
    for errors in (np.stack([c[0] for c in z]), np.stack([c[-1] for c in z]), np.concatenate(z)):
        assert (np.abs(errors.mean(axis=0)) <= 3 / np.sqrt(len(errors))).all()


@pytest.mark.slow
def test_split_conformal_under_covers_locally_on_heteroscedastic():
    # one cutoff for all θ covers less than 1 − α where the statistic's spread is widest,
    # by far more than ten standard deviations √(α(1 − α)/n) of a fitted level's coverage
    n = 50_000
    model = fab.examples.Heteroscedastic(1)
    theta = model.prior.sample(n, rng=0)
    t = model.evaluate(theta, model.simulate(theta, rng=1))
    calibrator = fab.Calibrator(method="marginal_conformal").fit_statistics(theta, t)
    cutoffs = calibrator.critical_values(MIDPOINTS, LEVELS)
    law = model.law(MIDPOINTS)
    worst = np.array([law.cdf(cutoffs[:, j]).min() for j in range(len(LEVELS))])
    assert (worst < LEVELS - 10 * np.sqrt(LEVELS * (1 - LEVELS) / n)).all()


def _count(theta, x):
    return x[:, 0] + 0 * theta[:, 0]


def _counting_conformal_coverage(method, n, draws):
    # per calibration draw, the marginal coverage over Counting's uniform prior of the
    # count itself as the statistic, whose marginal law has atoms at the integers, at
    # each level, non-randomized and randomized, (draws, 2, 3): the Poisson
    # probabilities of the counts at 1,000 midpoints of [0, 5], where the coverage is
    # smooth in θ, so the midpoint rule's error, below 10⁻⁵, is far below the tolerance.
    # The randomized p-value is lo + U (hi − lo), with hi the non-randomized one, so one
    # call with known draws gives lo, and the coverage is integrated over U exactly:
    # P(lo + U (hi − lo) > α) = clip((hi − α) / (hi − lo), 0, 1), which removes U's
    # variance from the Monte Carlo error
    model = fab.examples.Counting()
    theta = (np.arange(1_000)[:, None] + 0.5) / 1_000 * model.theta_max
    counts = np.arange(60.0)[:, None]  # beyond the largest mean, 21, by more than 8 sd
    pmf = stats.poisson(model.background + model.signal * theta).pmf(counts[:, 0]).T
    alpha = 1 - LEVELS[:, None, None]
    statistic = fab.Statistic(_count, discrete=True)
    rows = []
    for seed in range(draws):
        rng = np.random.default_rng([seed, n])
        calibration = model.prior.sample(n, rng=rng)
        t = model.simulate(calibration, rng=rng)[:, 0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", fab.CalibrationWarning)
            calibrator = fab.Calibrator(statistic, method=method, random_state=rng)
            calibrator.fit_statistics(calibration, t)
        hi = calibrator.pvalues(theta, counts).values
        p = calibrator.pvalues(theta, counts, randomize=True, rng=seed).values
        # the statistic draws nothing, so U is the first draw of the generator
        u = np.random.default_rng(seed).random(len(counts))[:, None]
        lo = (p - u * hi) / (1 - u)
        accepted = np.divide(
            hi[None] - alpha, hi[None] - lo[None], out=(hi[None] > alpha) * 1.0, where=hi > lo
        )
        rows.append(
            [
                (pmf[None] * (hi[None] > alpha)).sum(axis=1).mean(axis=1),
                (pmf[None] * accepted.clip(0, 1)).sum(axis=1).mean(axis=1),
            ]
        )
    return np.array(rows)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("method", "n", "draws"), [("marginal_conformal", 20, 2_000), ("partition", 2_000, 200)]
)
def test_randomized_conformal_sets_cover_exactly_on_a_discrete_statistic(method, n, draws):
    # the smoothed conformal p-value is uniform over calibration draws, test pair and U
    # (Vovk, Gammerman & Shafer 2005), within each cell for "partition", so randomized
    # sets cover exactly 1 − α on average over the prior, within three Monte Carlo
    # standard errors of the mean over the draws, as the tests above; the
    # non-randomized sets keep whole atoms and over-cover by more. Sizes: 20 pairs make
    # an error of one tie in the count, 1/21 in p, shift the coverage by 30 or more standard
    # errors of 2,000 draws (measured, DECISIONS #26); 2,000 give partition's tree cells
    # of its minimum size, 200 pairs (S8)
    coverage = _counting_conformal_coverage(method, n, draws)
    margin = 3 * coverage.std(axis=0, ddof=1) / np.sqrt(draws)
    fixed, randomized = coverage.mean(axis=0) - LEVELS
    assert (np.abs(randomized) <= margin[1]).all()
    assert (fixed > margin[0]).all()
