"""The exact local coverage of a fitted calibrator on the examples, shared by the slow
coverage tests, `benchmarks/calibrators` and the experiments of
`notes/experiments/2026-12-05-calibrators`.

At each θ of an evaluation grid the coverage of a fitted calibrator, C(θ) = P(λ(X; θ) ≤
ĉ_α(θ)), is computed from the example's exact law of the statistic, so no Monte Carlo
error enters the evaluation; the randomness is that of the calibration set alone.
"""

import functools
import warnings

import numpy as np
from scipy import stats

import fabulous as fab

LEVELS = np.array([0.68, 0.9, 0.95])
SIZES = (2_000, 10_000, 50_000)
SEEDS = range(5)
EXAMPLES = ("gaussian", "heteroscedastic", "heteroscedastic_2d", "counting")

# The worst deficit at n = 10,000 per level (0.68, 0.90, 0.95), mean and standard
# deviation over the five seeds, as measured for this implementation in
# notes/experiments/2026-12-05-calibrators/e3; where a model is one of issue #4's (M2 is
# "heteroscedastic", M4 "counting"), the values agree with e1 and e2 within their seed
# standard deviations. Lower these when a change lowers the measured deficits; those of
# "pvalue" were lowered to the values this file measures (the five seeds' mean and
# standard deviation of worst_deficit in tests/test_calibration_coverage.py at 10,000
# pairs) when it began to early-stop on held-out pairs (#120), on "counting" when it
# began to read Ĝ below each value (#124), and when its default learner became
# NeuralMonotone (#148), with the sample standard deviation. Those of "quantile" and
# "quantile_conformal" were measured by this file when their default learner became
# NeuralQuantile (#154), at the commit that made it so; on "counting" some rose, which a
# change of learner may do (0.028 to 0.035 for "quantile" at 0.9, and 0.016 to 0.035
# and 0.017 to 0.027 for "quantile_conformal" at 0.9 and 0.95). Those of "quantile" were
# remeasured when the network's intercept was set to its pinball minimizer (#154), which
# keeps the coverage averaged over the proposal nominal; each moved by less than its
# standard deviation.
RECORDED = {
    ("gaussian", "quantile"): ([0.022, 0.020, 0.013], [0.007, 0.007, 0.006]),
    ("gaussian", "pvalue"): ([0.023, 0.010, 0.011], [0.013, 0.004, 0.005]),
    ("heteroscedastic", "quantile"): ([0.038, 0.025, 0.019], [0.008, 0.013, 0.009]),
    ("heteroscedastic", "pvalue"): ([0.050, 0.033, 0.031], [0.012, 0.008, 0.008]),
    ("heteroscedastic_2d", "quantile"): ([0.076, 0.047, 0.035], [0.017, 0.011, 0.010]),
    ("heteroscedastic_2d", "pvalue"): ([0.112, 0.086, 0.068], [0.022, 0.019, 0.013]),
    ("counting", "quantile"): ([0.013, 0.035, 0.035], [0.004, 0.012, 0.013]),
    ("counting", "pvalue"): ([0.038, 0.030, 0.021], [0.042, 0.023, 0.014]),
    ("gaussian", "quantile_conformal"): ([0.021, 0.017, 0.012], [0.006, 0.008, 0.006]),
    ("heteroscedastic", "quantile_conformal"): ([0.034, 0.019, 0.014], [0.007, 0.007, 0.003]),
    ("heteroscedastic_2d", "quantile_conformal"): ([0.070, 0.042, 0.028], [0.013, 0.013, 0.009]),
    ("counting", "quantile_conformal"): ([0.004, 0.035, 0.027], [0.008, 0.012, 0.015]),
}


class ExactRatio:
    # the exact log ratio of GaussianMean: log N(x; θ, σ²I) − log N(x; 0, (σ² + τ²)I)
    def __init__(self, model):
        self.model = model

    def log_ratio(self, theta, x):
        x, theta = np.asarray(x), np.asarray(theta)
        likelihood = stats.norm(theta, self.model.sigma).logpdf(x).sum(axis=1)
        evidence = stats.norm(0, np.hypot(self.model.sigma, self.model.prior_scale)).logpdf(x)
        return likelihood - evidence.sum(axis=1)


def example(name):
    # the example, its statistic's name and the evaluation grid on the proposal's support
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
    raise ValueError(f"name must be one of {', '.join(EXAMPLES)}, got {name!r}")


@functools.cache
def coverage(name, method, n, seed, estimator=None):
    # the exact coverage at each grid point and level, (m, 3), and the grid's weights
    # under the proposal, (m,)
    model, statistic_name, grid = example(name)

    def evaluate(theta, x):
        return model.evaluate(theta, x, statistic=statistic_name)

    statistic = fab.Statistic(evaluate, discrete=name == "counting")
    levels = LEVELS if method in ("quantile", "quantile_conformal") else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)  # budget, at 2,000 pairs
        calibrator = fit(
            model, statistic, n, seed, method=method, levels=levels, estimator=estimator
        )
        law = model.law(grid, statistic=statistic_name)
        if method == "pvalue" and name == "counting":
            # the accepted atoms are those with p̂ > α, as the calibrator computes p̂ at a
            # value t of the statistic at θ
            pvalues = calibrator._pvalues_at(law.support.T, grid).T
            accepted = pvalues[:, None, :] > 1 - LEVELS[:, None]
            covered = (law.pmf[:, None] * accepted).sum(axis=2)
        else:
            covered = law_coverage(law, calibrator.critical_values(grid, LEVELS))
    weights = np.exp(model.prior.log_prob(grid))
    return covered, weights / weights.sum()


def fit(model, statistic, n, seed, **options):
    # a calibrator fitted on n pairs from the model's prior, seeded by (seed, n)
    rng = np.random.default_rng([seed, n])
    theta = model.prior.sample(n, rng=rng)
    x = model.simulate(theta, rng=rng)
    return fab.Calibrator(statistic, **options).fit(theta, x, rng=rng)


def law_coverage(law, cutoffs, shift=0.0):
    # P(Λ_θ + shift ≤ ĉ(θ)) at each θ and level, (m, k), for cutoffs (m, k)
    return np.column_stack([law.cdf(cutoffs[:, j] - shift) for j in range(cutoffs.shape[1])])
