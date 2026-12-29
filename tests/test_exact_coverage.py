"""The harness of the exact coverage tests, `tests/exact_coverage.py`, against simulation
and against the examples' own laws."""

import numpy as np
import pytest

from tests.exact_coverage import HARD, LEVELS, calibrate, evaluate, example, law_coverage


@pytest.mark.parametrize("name", [name for name in HARD if name != "nuisance"])
def test_the_law_of_a_hard_case_agrees_with_simulation(name):
    # the share of 20,000 statistics at most t is binomial with the exact probability; over
    # the 80 comparisons of the four cases, 4.5 standard deviations are exceeded by chance
    # once in 2,000 runs
    model, _, grid = example(name)
    theta = grid[np.linspace(0, len(grid) - 1, 5).astype(int)]
    draws = 20_000
    paired = np.repeat(theta, draws, axis=0)
    x = model.simulate(paired, rng=np.random.default_rng(0))
    t = model.statistic().paired(paired, x).reshape(len(theta), draws)
    law = model.law(theta)
    finite = np.sort(np.where(np.isfinite(t), t, np.nan), axis=1)
    for cutoffs in (*finite[:, [1_000, 6_000, 13_000]].T, np.full(len(theta), 1e300)):
        exact = law.cdf(cutoffs)
        share = (t <= cutoffs[:, None]).mean(axis=1)
        assert (np.abs(share - exact) <= 4.5 * np.sqrt(exact * (1 - exact) / draws)).all()


@pytest.mark.parametrize("name", ["counting", "nuisance"])
def test_coverage_summed_over_counts_agrees_with_the_law_of_the_statistic(name):
    # the sum over the counts of whether their sets hold θ equals P(Λ_θ ≤ ĉ(θ)) by the
    # example's law, up to the 4e-9 of probability at most that the sum leaves out
    calibrator = calibrate(name, "partition", 2_000, 0)
    model, statistic, grid = example(name)
    expected = law_coverage(
        model.law(grid, statistic=statistic), calibrator.critical_values(grid[:, :1], LEVELS)
    )
    np.testing.assert_allclose(evaluate(name, calibrator)[0], expected, rtol=0, atol=1e-8)


def test_sets_that_accept_an_infinite_statistic_cover_its_atom():
    # the split-conformal cutoff at 0.9 and 0.95 is +inf, since 0.3 of the statistics are
    covered, _ = evaluate("infinite", calibrate("infinite", "marginal_conformal", 2_000, 0))
    assert (covered[:, 0] < 0.7).all()
    np.testing.assert_allclose(covered[:, 1:], 1.0)
