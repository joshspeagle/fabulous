"""The exact local coverage of a fitted calibrator on the examples, shared by the slow
coverage tests, `benchmarks/calibrators`, `benchmarks/coverage` and the experiments of
`notes/experiments/2026-12-05-calibrators`.

At each θ of an evaluation grid the coverage of a fitted calibrator, C(θ) = P(λ(X; θ) ≤
ĉ_α(θ)), is computed from the example's exact law of the statistic, so no Monte Carlo
error enters the evaluation; the randomness is that of the calibration set alone.
"""

import functools
import json
import warnings
from pathlib import Path

import numpy as np
from scipy import stats

import fabulous as fab

LEVELS = np.array([0.68, 0.9, 0.95])
SIZES = (2_000, 10_000, 50_000)
SEEDS = range(5)
EXAMPLES = ("gaussian", "heteroscedastic", "heteroscedastic_2d", "counting")
HARD = ("scale", "infinite", "step", "edge", "nuisance")
NUISANCE_GRID = np.linspace(0.6, 1.4, 9)[:, None]  # of "nuisance", over OnOff's range of ν

# One file for each method, so that changes to different methods edit different files. It
# holds the worst deficit at n = 10,000 per level (0.68, 0.90, 0.95) on the smooth
# examples, mean and standard deviation over the five seeds. For the hard cases it names
# the levels that the method fails, with the cause and the plan, and the levels that are
# undecided: their mean deficit is within two standard errors of the bound of
# tests/test_calibration_coverage.py, so it shows neither a failure nor a pass. Lower a
# value when a change lowers the measured deficits.
_RECORDS = {
    path.stem: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((Path(__file__).parent / "recorded_coverage").glob("*.json"))
}
RECORDED = {
    (name, method): (values["mean"], values["sd"])
    for method, record in _RECORDS.items()
    for name, values in record["worst_deficit"].items()
}


def _by_level(key):
    # {(hard case, method, level): reason} of the entries under key
    return {
        (name, method, level): entry["reason"]
        for method, record in _RECORDS.items()
        for name, entry in record[key].items()
        for level in entry["levels"]
    }


EXPECTED_FAILURES = _by_level("expected_failures")
UNDECIDED = _by_level("undecided")


class ExactRatio:
    # the exact log ratio of GaussianMean: log N(x; θ, σ²I) − log N(x; 0, (σ² + τ²)I)
    def __init__(self, model):
        self.model = model

    def log_ratio(self, theta, x):
        x, theta = np.asarray(x), np.asarray(theta)
        likelihood = stats.norm(theta, self.model.sigma).logpdf(x).sum(axis=1)
        evidence = stats.norm(0, np.hypot(self.model.sigma, self.model.prior_scale)).logpdf(x)
        return likelihood - evidence.sum(axis=1)


class _Uniform:
    def __init__(self, low, high):
        self.low, self.high = low, high

    def sample(self, m, *, rng):
        return rng.uniform(self.low, self.high, (m, 1))

    def log_prob(self, theta):
        return stats.uniform(self.low, self.high - self.low).logpdf(theta[:, 0])


class ScaledNoise:
    # X ∣ θ ~ N(0, s(θ)²) with probability 1 − q and X = +inf with probability q, θ uniform
    # on [low, high], and λ(x; θ) = x². The standard normal X/s(θ) has a χ²₁ square, so
    # P(Λ_θ ≤ t) = (1 − q) F(t/s(θ)²) for finite t, with F the cdf of χ²₁
    def __init__(self, scale, low, high, infinite=0.0):
        self.scale, self.infinite, self.prior = scale, infinite, _Uniform(low, high)

    def simulate(self, theta, *, rng):
        x = self.scale(theta) * rng.standard_normal(theta.shape)
        x[rng.random(len(x)) < self.infinite] = np.inf
        return x

    def statistic(self, name=None):
        return fab.Statistic(_square)

    def law(self, theta, *, statistic=None):
        return _ScaledLaw(self.scale(theta[:, 0]), self.infinite)


class _ScaledLaw:
    # its cdf is P(Λ_θ ≤ t, Λ_θ < ∞), without the atom q even at t = +inf, since a set can
    # reject λ = +inf there
    def __init__(self, scale, infinite):
        self.scale, self.infinite = scale, infinite

    def cdf(self, t):
        return (1 - self.infinite) * stats.chi2(1).cdf(t / self.scale**2)


def _square(theta, x):
    return x[:, 0] ** 2


def _hard_example(name):
    # each case isolates one property that the smooth examples lack
    if name == "scale":
        # the statistic's scale s² varies by a factor 10⁶ over the proposal
        model = ScaledNoise(lambda theta: 10**theta, -1.5, 1.5)
        return model, None, np.linspace(-1.5, 1.5, 200)[:, None]
    if name == "infinite":
        # P(Λ_θ = +inf) = 0.3 > α at the levels 0.9 and 0.95, whose sets cover only if they
        # accept +inf
        model = ScaledNoise(np.ones_like, -1, 1, infinite=0.3)
        return model, None, np.linspace(-1, 1, 200)[:, None]
    if name == "step":
        # s jumps from 1 to 2 at θ = 0, halfway between two points of the grid
        model = ScaledNoise(lambda theta: np.where(theta < 0, 1.0, 2.0), -1, 1)
        return model, None, np.linspace(-1, 1, 200)[:, None]
    if name == "edge":
        # s falls from 10 at θ = 0 toward 1, its excess by a factor e for each 1% of the
        # range, which ten steps of the grid resolve
        model = ScaledNoise(lambda theta: 1 + 9 * np.exp(-100 * theta), 0, 1)
        return model, None, np.linspace(0, 1, 1_001)[:, None]
    # the counts of OnOff, whose background is ν times its nominal value: each θ with every
    # ν of the nuisance grid, over which the calibrator takes its maximum. The law of the
    # likelihood ratio at ν = 1 moves strongly with ν. A step of 0.5 in θ moves the mean of
    # N_on by 7.5, about its smallest standard deviation, √(0.6 · 70) = 6.5
    theta = np.linspace(0, 5, 11)
    nu = NUISANCE_GRID[:, 0]
    grid = np.column_stack([np.repeat(theta, len(nu)), np.tile(nu, len(theta))])
    return fab.examples.OnOff(), "fixed_background", grid


def example(name):
    # the example, its statistic's name and the evaluation grid on the proposal's support,
    # of (θ, ν) with a nuisance
    if name == "gaussian":
        return fab.examples.GaussianMean(1), "waldo", np.linspace(-4, 4, 200)[:, None]
    if name == "heteroscedastic":
        return fab.examples.Heteroscedastic(1), None, np.linspace(-5, 5, 200)[:, None]
    if name == "heteroscedastic_2d":
        axis = np.linspace(-5, 5, 30)
        grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        return fab.examples.Heteroscedastic(2), None, grid
    if name == "counting":
        return fab.examples.Counting(), None, np.linspace(0, 5, 200)[:, None]
    if name in HARD:
        return _hard_example(name)
    raise ValueError(f"name must be one of {', '.join(EXAMPLES + HARD)}, got {name!r}")


@functools.cache
def coverage(name, method, n, seed, estimator=None, levels=tuple(LEVELS)):
    # the exact coverage at each grid point and level, (m, k), and the grid's weights
    # under the proposal, (m,)
    calibrator = calibrate(name, method, n, seed, levels=levels, estimator=estimator)
    return evaluate(name, calibrator, levels)


def calibrate(name, method, n, seed, *, levels=LEVELS, estimator=None):
    model, statistic_name, _ = example(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)  # budget, at 2,000 pairs
        return fit(
            model,
            model.statistic(statistic_name),
            n,
            seed,
            method=method,
            levels=levels if method in ("quantile", "quantile_conformal") else None,
            estimator=estimator,
            nuisance_grid=NUISANCE_GRID if name == "nuisance" else None,
        )


def evaluate(name, calibrator, levels=LEVELS):
    # coverage's result for a fitted calibrator
    model, statistic_name, grid = example(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        warnings.simplefilter("ignore", fab.GridWarning)
        if name in ("counting", "nuisance"):
            covered = _count_coverage(calibrator, model, grid, levels)
        else:
            cutoffs = calibrator.critical_values(grid, levels)
            covered = law_coverage(model.law(grid, statistic=statistic_name), cutoffs)
            if name == "infinite":
                # whether a set holds θ at λ = +inf is read from the sets, since a p-value
                # of 0 there rejects θ whatever the critical value (spec §7.3)
                accepted = calibrator.confidence_sets(grid, [[np.inf]], levels).mask[0].T
                covered = covered + model.infinite * accepted
    weights = np.exp(model.prior.log_prob(grid))
    return covered, weights / weights.sum()


def _count_coverage(calibrator, model, grid, levels):
    # Σₓ P(X = x) 1[the set at x holds θ] over the counts x, at each grid point, (m, k); the
    # counts left out at either end of a range have a probability below 1e-9 at every
    # point, far below the 1e-3 to which deficits are read
    if grid.shape[1] == 1:
        means = model.background + model.signal * grid
    else:
        background = model.background * grid[:, 1]
        means = np.column_stack([background + model.signal * grid[:, 0], model.tau * background])
    ranges = [
        np.arange(stats.poisson(mean.min()).ppf(1e-9), stats.poisson(mean.max()).isf(1e-9) + 1)
        for mean in means.T
    ]
    x = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, len(ranges))
    theta, index = np.unique(grid[:, 0], return_inverse=True)
    mask = calibrator.confidence_sets(theta[:, None], x, levels).mask  # (counts, k, θ)
    covered = []
    for mean, j in zip(means, index, strict=True):
        pmfs = [stats.poisson(mu).pmf(counts) for mu, counts in zip(mean, ranges, strict=True)]
        covered.append(functools.reduce(np.multiply.outer, pmfs).ravel() @ mask[:, :, j])
    return np.array(covered)


def simulate(model, n, seed):
    # n pairs from the model's prior and the generator that goes on to fit them, seeded by
    # (seed, n)
    rng = np.random.default_rng([seed, n])
    theta = model.prior.sample(n, rng=rng)
    return theta, model.simulate(theta, rng=rng), rng


def fit(model, statistic, n, seed, **options):
    theta, x, rng = simulate(model, n, seed)
    return fab.Calibrator(statistic, **options, random_state=rng).fit(theta, x)


def law_coverage(law, cutoffs, shift=0.0):
    # P(Λ_θ + shift ≤ ĉ(θ)) at each θ and level, (m, k), for cutoffs (m, k)
    return np.column_stack([law.cdf(cutoffs[:, j] - shift) for j in range(cutoffs.shape[1])])
