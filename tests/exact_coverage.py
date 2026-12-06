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

import fabulous as fab

LEVELS = np.array([0.68, 0.9, 0.95])
SIZES = (2_000, 10_000, 50_000)
SEEDS = range(5)
EXAMPLES = ("gaussian", "heteroscedastic", "heteroscedastic_2d", "counting")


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
    rng = np.random.default_rng([seed, n])
    theta = model.prior.sample(n, rng=rng)
    x = model.simulate(theta, rng=rng)

    def evaluate(x, theta):
        return model.evaluate(x, theta, statistic=statistic_name)

    statistic = fab.Statistic(evaluate, discrete=name == "counting")
    levels = LEVELS if method == "quantile" else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)  # budget, at 2,000 pairs
        calibrator = fab.Calibrator(statistic, method=method, levels=levels, estimator=estimator)
        calibrator = calibrator.fit(theta, x, rng=rng)
        law = model.law(grid, statistic=statistic_name)
        if method == "pvalue" and name == "counting":
            # the accepted atoms are those with p̂ > α; p-values become public in 3.6
            k = law.support.shape[1]
            pvalues = calibrator._method.pvalues(law.support.ravel(), np.repeat(grid, k, axis=0))
            accepted = pvalues.reshape(-1, 1, k) > 1 - LEVELS[:, None]
            covered = (law.pmf[:, None] * accepted).sum(axis=2)
        else:
            cutoffs = calibrator.critical_values(grid, LEVELS)
            covered = np.column_stack([law.cdf(cutoffs[:, j]) for j in range(len(LEVELS))])
    weights = np.exp(model.prior.log_prob(grid))
    return covered, weights / weights.sum()
