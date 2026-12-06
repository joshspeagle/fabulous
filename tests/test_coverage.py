"""End-to-end coverage of the pipeline, from a statistic to sets, on the Gaussian mean
(test-plan §4)."""

import functools

import numpy as np
import pytest
from scipy import stats

import fabulous as fab
from tests.exact_coverage import LEVELS
from tests.test_calibration_coverage import RECORDED

# 10,000 calibration pairs: the budget whose worst local deficits are recorded in
# tests/test_calibration_coverage.py; 2,000 replicates per θ (test-plan §4)
N, REPLICATES = 10_000, 2_000
# the bad posterior: shifted by one posterior standard deviation and twice too narrow,
# the overconfident failure of neural posteriors (DECISIONS #30)
SHIFT, WIDEN = 1.0, 0.5


def _grid(dim):
    # 20 points in 1-D, 5 × 5 in 2-D, over ±2 prior standard deviations
    axis = np.linspace(-4, 4, 20 if dim == 1 else 5)
    return np.stack(np.meshgrid(*[axis] * dim, indexing="ij"), axis=-1).reshape(-1, dim)


def _fit(statistic, model, **options):
    rng = np.random.default_rng([0, N])
    theta = model.prior.sample(N, rng=rng)
    calibrator = fab.Calibrator(statistic, **options)
    return calibrator.fit(theta, model.simulate(theta, rng=rng), rng=rng)


@functools.cache
def _replicates(dim):
    # REPLICATES observations at each point of the grid, θ-major
    model = fab.examples.GaussianMean(dim)
    theta = np.repeat(_grid(dim), REPLICATES, axis=0)
    return theta, model.simulate(theta, rng=np.random.default_rng([1, dim]))


def _pipeline(calibrator, dim):
    # the sets of the replicates on the grid, and how many of them contain their θ, (m, k)
    theta, x = _replicates(dim)
    sets = calibrator.confidence_sets(x, fab.Grid(_grid(dim)), LEVELS, rng=2)
    hits = sets.contains(theta, rng=3).reshape(-1, REPLICATES, len(LEVELS)).sum(axis=1)
    return sets, hits


def _agrees(hits, exact):
    # each count of hits is binomial with the exact probability; the Clopper–Pearson
    # interval of each at confidence 0.999^(1/m) (Šidák) holds it, all m together with
    # probability 0.999, so the test fails by chance once in a thousand runs
    confidence = 0.999 ** (1 / hits.size)
    for k, p in zip(hits.ravel(), exact.ravel(), strict=True):
        interval = stats.binomtest(int(k), REPLICATES).proportion_ci(confidence, method="exact")
        if not interval.low <= p <= interval.high:
            return False
    return True


def _statistic(name, model):
    posterior = model.posterior
    if name == "log_posterior":
        return fab.LogPosterior(posterior)
    if name == "posterior_ratio":
        return fab.PosteriorRatio(posterior, model.prior)
    return fab.Waldo.from_moments(posterior.mean, posterior.cov)


def _exact(name, model, theta, cutoffs):
    # P(λ(X; θ) ≤ ĉ(θ)) from the example's exact law; the PosteriorRatio statistic is the
    # log-posterior one plus log π(θ)
    law = model.law(theta, statistic="waldo" if name == "waldo" else "log_posterior")
    shift = model.prior.log_prob(theta) if name == "posterior_ratio" else 0.0
    return np.column_stack([law.cdf(cutoffs[:, j] - shift) for j in range(len(LEVELS))])


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # 20 or 25 points, by design
# in 2-D, 10,000 pairs are few for 0.95; the local error is what the test measures
@pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")
@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("name", ["log_posterior", "posterior_ratio", "waldo"])
def test_the_pipeline_covers_as_its_fitted_calibrator_implies(name, dim):
    # The default calibrator's sets, built on a grid and asked whether they contain the
    # true θ, cover at each θ as the exact law of the statistic at the fitted cutoffs
    # says: inversion and membership add no error to the calibration's
    model = fab.examples.GaussianMean(dim)
    calibrator = _fit(_statistic(name, model), model)
    theta = _grid(dim)
    exact = _exact(name, model, theta, calibrator.critical_values(theta, LEVELS))
    assert _agrees(_pipeline(calibrator, dim)[1], exact)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")
def test_a_bad_posterior_gives_larger_sets_that_still_cover_and_credible_regions_that_do_not():
    # The calibration, not the posterior, makes the sets valid (spec §2.1). With the bad
    # posterior N(kx + s√v, w²v), kX − θ + s√v ~ N((k − 1)θ + s√v, kv), so
    # λ = −log π̂(θ ∣ x) = (1/2) log(2πw²v) + (k/(2w²)) χ²₁(‖(k − 1)θ + s√v‖²/(kv))
    model = fab.examples.GaussianMean(1)
    k, v = model.shrinkage, model.variance
    bad = model.misspecified_posterior(shift=SHIFT, widen=WIDEN)
    calibrator = _fit(fab.LogPosterior(bad), model)
    theta = _grid(1)
    cutoffs = calibrator.critical_values(theta, LEVELS)
    chi2 = stats.ncx2(1, ((k - 1) * theta + SHIFT * np.sqrt(v)) ** 2 / (k * v))
    scaled = (cutoffs - 0.5 * np.log(2 * np.pi * WIDEN**2 * v)) * 2 * WIDEN**2 / k
    exact = chi2.cdf(scaled)
    sets, hits = _pipeline(calibrator, 1)
    assert _agrees(hits, exact)

    # its worst local deficit is within that recorded for the exact posterior's Waldo
    # statistic with the same calibrator and budget, mean plus three standard deviations
    # over seeds, so its validity is that of the calibration alone
    mean, sd = (np.array(values) for values in RECORDED["gaussian", "pvalue"])
    assert (LEVELS - exact.min(axis=0) <= mean + 3 * sd).all()

    # the shift costs size: the exact Neyman sets of the shifted statistic are about a
    # quarter longer than those of the exact posterior
    exact_posterior = _fit(fab.LogPosterior(model.posterior), model)
    reference, _ = _pipeline(exact_posterior, 1)
    assert (sets.mask.mean(axis=(0, 2)) > reference.mask.mean(axis=(0, 2))).all()

    # its credible regions, ‖μ̂(x) − θ‖²/σ̂² ≤ χ²₁ quantile, cover as little as 0.11 at 0.9
    # (at θ = −4); asserted below the level by more than five binomial standard errors
    theta_rep, x = _replicates(1)
    distance = ((bad.mean(x) - theta_rep) ** 2 / bad.cov(x)).ravel()
    inside = distance[:, None] <= stats.chi2(1).ppf(LEVELS)
    credible = inside.reshape(-1, REPLICATES, len(LEVELS)).mean(axis=1)
    se = np.sqrt(LEVELS * (1 - LEVELS) / REPLICATES)
    assert (credible.min(axis=0) < LEVELS - 5 * se).all()


class _GaussianRatio:
    # log p(x ∣ θ) of X ~ N(θ, σ²), a ratio estimator up to a function of x alone
    def __init__(self, sigma):
        self.sigma = sigma

    def log_ratio(self, theta, x):
        return -0.5 * ((np.asarray(x) - theta) ** 2).sum(axis=1) / self.sigma**2


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")
# two of the fresh θ lie beyond the calibration's, as prior draws do
@pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")
@pytest.mark.parametrize("name", ["waldo_samples", "acore", "bff"])
def test_the_statistics_without_an_exact_law_cover_on_average_over_the_prior(name):
    # Sampled Waldo, ACORE and BFF have no closed-form law here, so they are held to what
    # quantile calibration guarantees: averaged over the prior, coverage is 1 − α up to the
    # sampling error √(α(1 − α)/n) of the fitted fraction, estimated on m fresh pairs whose
    # binomial error √(α(1 − α)/m) adds to it (DECISIONS #30)
    model = fab.examples.GaussianMean(1)
    ratio = _GaussianRatio(model.sigma)
    statistic = {
        "waldo_samples": lambda: fab.Waldo(model.posterior, n_samples=200),
        "acore": lambda: fab.ACORE(ratio, reference=fab.Grid.regular([-10, 10], 201)),
        "bff": lambda: fab.BFF(ratio, reference=model.prior.sample(200, rng=4)),
    }[name]()
    calibrator = _fit(statistic, model, levels=LEVELS)
    m = 4_000
    rng = np.random.default_rng(5)
    theta = model.prior.sample(m, rng=rng)
    sets = calibrator.confidence_sets(model.simulate(theta, rng=rng), fab.Grid(_grid(1)), LEVELS)
    covered = sets.contains(theta, rng=6).mean(axis=0)
    sd = np.sqrt(LEVELS * (1 - LEVELS) * (1 / N + 1 / m))
    assert (covered >= LEVELS - 3 * sd).all()
