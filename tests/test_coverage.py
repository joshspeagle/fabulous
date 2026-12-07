"""End-to-end coverage of the pipeline, from a statistic to sets, on the Gaussian mean
(test-plan §4)."""

import functools

import numpy as np
import pytest
from scipy import stats

import fabulous as fab
from tests.exact_coverage import LEVELS, RECORDED, ExactRatio, fit, law_coverage

# 10,000 calibration pairs: the budget whose worst local deficits are RECORDED; 2,000
# replicates per θ (test-plan §4)
N, REPLICATES = 10_000, 2_000
# the bad posterior: shifted by one posterior standard deviation and twice too narrow,
# the overconfident failure of neural posteriors (DECISIONS #30)
SHIFT, WIDEN = 1.0, 0.5
# 20 points in 1-D, 5 × 5 in 2-D, over ±2 prior standard deviations
GRIDS = {dim: fab.Grid.regular([[-4, 4]] * dim, 20 if dim == 1 else 5) for dim in (1, 2)}
MODELS = {dim: fab.examples.GaussianMean(dim) for dim in (1, 2)}


@functools.cache
def _replicates(dim):
    # REPLICATES observations at each point of the grid, θ-major
    theta = np.repeat(GRIDS[dim].points, REPLICATES, axis=0)
    return theta, MODELS[dim].simulate(theta, rng=np.random.default_rng([1, dim]))


def _pipeline(calibrator, dim):
    # how many of the replicates at each grid point have a set that contains it, (m, k):
    # each point's sets are built on that point alone, since the full grid's other points
    # would cost m times as much for nothing, and must agree with contains
    theta, x = _replicates(dim)
    hits = []
    for j, point in enumerate(GRIDS[dim].points):
        rows = slice(j * REPLICATES, (j + 1) * REPLICATES)
        sets = calibrator.confidence_sets(fab.Grid(point[None]), x[rows], LEVELS)
        inside = sets.contains(theta[rows])
        np.testing.assert_array_equal(inside, sets.mask[:, :, 0])
        hits.append(inside.sum(axis=0))
    return np.array(hits)


def _agrees(hits, exact):
    # each count of hits is binomial with the exact probability: whether its two-sided
    # Clopper–Pearson interval at confidence 0.999^(1/m) (Šidák) holds it, so that all m
    # hold together with probability 0.999 and the test fails by chance once in a
    # thousand runs
    tail = (1 - 0.999 ** (1 / hits.size)) / 2
    low = np.where(hits > 0, stats.beta.ppf(tail, hits, REPLICATES - hits + 1), 0.0)
    high = np.where(hits < REPLICATES, stats.beta.ppf(1 - tail, hits + 1, REPLICATES - hits), 1.0)
    return (low <= exact) & (exact <= high)


# each statistic with the exact posterior, the name of its law among the example's, and
# whether it adds log π(θ) to that law's statistic (PosteriorRatio)
EXACT = {
    "log_posterior": (lambda model: fab.LogPosterior(model.posterior), "log_posterior", False),
    "posterior_ratio": (
        lambda model: fab.PosteriorRatio(model.posterior, model.prior),
        "log_posterior",
        True,
    ),
    "waldo": (
        lambda model: fab.Waldo.from_moments(model.posterior.mean, model.posterior.cov),
        "waldo",
        False,
    ),
}


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # coarse grids, by design
# in 2-D, 10,000 pairs are few for 0.95; the local error is what the test measures
@pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")
@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("name", list(EXACT))
def test_the_pipeline_covers_as_its_fitted_calibrator_implies(name, dim):
    # The default calibrator's sets, built on a grid and asked whether they contain the
    # true θ, cover at each θ as the exact law of the statistic at the fitted cutoffs
    # says: inversion and membership add no error to the calibration's
    build, law_name, ratio = EXACT[name]
    model, theta = MODELS[dim], GRIDS[dim].points
    calibrator = fit(model, build(model), N, 0)
    shift = model.prior.log_prob(theta) if ratio else 0.0
    law = model.law(theta, statistic=law_name)
    exact = law_coverage(law, calibrator.critical_values(theta, LEVELS), shift)
    assert _agrees(_pipeline(calibrator, dim), exact).all()


def _bad_coverage(calibrator, model, theta):
    # P(λ(X; θ) ≤ ĉ(θ)) for the bad posterior's log-posterior statistic, (m, k): with the
    # posterior N(kx + s√v, w²v), kX − θ + s√v ~ N((k − 1)θ + s√v, kv), so
    # λ = (1/2) log(2πw²v) + (k/(2w²)) χ²₁(‖(k − 1)θ + s√v‖²/(kv))
    k, v = model.shrinkage, model.variance
    cutoffs = calibrator.critical_values(theta, LEVELS)
    chi2 = stats.ncx2(1, ((k - 1) * theta + SHIFT * np.sqrt(v)) ** 2 / (k * v))
    return chi2.cdf((cutoffs - 0.5 * np.log(2 * np.pi * WIDEN**2 * v)) * 2 * WIDEN**2 / k)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")
def test_a_bad_posterior_gives_larger_sets_that_still_cover_and_credible_regions_that_do_not():
    # The calibration, not the posterior, makes the sets valid (spec §2.1)
    model = MODELS[1]
    bad = model.misspecified_posterior(shift=SHIFT, widen=WIDEN)
    calibrator = fit(model, fab.LogPosterior(bad), N, 0)
    exact = _bad_coverage(calibrator, model, GRIDS[1].points)
    assert _agrees(_pipeline(calibrator, 1), exact).all()

    # its worst local deficit, on the 200 points over which the deficits were recorded,
    # is within that recorded for the exact posterior's Waldo statistic with the same
    # calibrator and budget, mean plus three standard deviations over seeds, so its
    # validity is that of the calibration alone
    fine = np.linspace(-4, 4, 200)[:, None]
    deficit = LEVELS - _bad_coverage(calibrator, model, fine).min(axis=0)
    mean, sd = (np.array(values) for values in RECORDED["gaussian", "pvalue"])
    assert (deficit <= mean + 3 * sd).all()

    # the shift costs size: exact Neyman sets of the shifted statistic are about a quarter
    # longer than those of the exact posterior, which a calibrated set's error of a few
    # hundredths in coverage does not undo
    theta_rep, x = _replicates(1)
    sets = calibrator.confidence_sets(GRIDS[1], x, LEVELS)
    reference = model.confidence_sets(GRIDS[1], x, LEVELS, statistic="log_posterior")
    assert (sets.mask.mean(axis=(0, 2)) > reference.mask.mean(axis=(0, 2))).all()

    # its credible regions, ‖μ̂(x) − θ‖²/σ̂² ≤ χ²₁ quantile, cover as little as 0.11 at 0.9
    # (at θ = −4); asserted below the level by more than five binomial standard errors
    distance = fab.Waldo.from_moments(bad.mean, bad.cov).paired(theta_rep, x)
    inside = distance[:, None] <= stats.chi2(1).ppf(LEVELS)
    credible = inside.reshape(-1, REPLICATES, len(LEVELS)).mean(axis=1)
    se = np.sqrt(LEVELS * (1 - LEVELS) / REPLICATES)
    assert (credible.min(axis=0) < LEVELS - 5 * se).all()


RATIO = ExactRatio(MODELS[1])
WITHOUT_LAW = {
    "waldo_samples": lambda: fab.Waldo(MODELS[1].posterior, n_samples=200),
    "acore": lambda: fab.ACORE(RATIO, reference=fab.Grid.regular([-10, 10], 201)),
    "bff": lambda: fab.BFF(RATIO, reference=MODELS[1].prior.sample(200, rng=4)),
}


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")
# two of the fresh θ lie beyond the calibration's, as prior draws do
@pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")
@pytest.mark.parametrize("name", list(WITHOUT_LAW))
def test_the_statistics_without_an_exact_law_cover_on_average_over_the_prior(name):
    # Sampled Waldo, ACORE and BFF have no closed-form law here, so they are held to what
    # quantile calibration guarantees: averaged over the prior, coverage is 1 − α up to the
    # sampling error √(α(1 − α)/n) of the fitted fraction, estimated on m fresh pairs whose
    # binomial error √(α(1 − α)/m) adds to it (DECISIONS #30)
    model = MODELS[1]
    calibrator = fit(model, WITHOUT_LAW[name](), N, 0, levels=LEVELS)
    m = 4_000
    rng = np.random.default_rng(5)
    theta = model.prior.sample(m, rng=rng)
    # membership at each θ itself; the set's grid is irrelevant to it
    sets = calibrator.confidence_sets([[0.0]], model.simulate(theta, rng=rng), LEVELS, rng=rng)
    covered = sets.contains(theta, rng=rng).mean(axis=0)
    # one-sided, at Šidák confidence 0.999^(1/9) for the nine assertions of the three
    # statistics, as in _agrees
    z = stats.norm.ppf(0.999 ** (1 / (len(WITHOUT_LAW) * len(LEVELS))))
    sd = np.sqrt(LEVELS * (1 - LEVELS) * (1 / N + 1 / m))
    assert (covered >= LEVELS - z * sd).all()
