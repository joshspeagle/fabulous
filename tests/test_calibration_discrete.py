import warnings

import numpy as np
import pytest

import fabulous as fab
from tests.calibration_cases import QUICK, THETA, X


def test_a_discrete_statistic_projects_quantile_cutoffs_onto_its_values():
    model = fab.examples.Counting()
    statistic = model.statistic()
    theta = model.prior.sample(3000, rng=0)
    x = model.simulate(theta, rng=1)
    grid = np.linspace(0.1, 4.9, 21)[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        projected = fab.Calibrator(statistic, levels=0.9, estimator=QUICK, random_state=2)
        projected.fit(theta, x)
        # the same learner, fitted on the same statistics, without the projection
        raw = fab.Calibrator(
            fab.Statistic(model.evaluate), levels=0.9, estimator=QUICK, random_state=2
        )
        raw.fit(theta, x)
    cutoffs = projected.critical_values(grid, 0.9)
    law = model.law(grid)
    on_support = np.isclose(law.support, cutoffs[:, None], rtol=0, atol=1e-12).any(axis=1)
    assert on_support.all()
    # projection never lowers coverage: it only raises cutoffs
    assert (law.cdf(cutoffs) >= law.cdf(raw.critical_values(grid, 0.9))).all()


def test_a_discrete_pvalue_reads_below_each_value_and_agrees_with_its_critical_value():
    # G(t ∣ θ) = P(Λ ≥ t) is flat just below each value of a discrete statistic and
    # jumps at it, where a cutoff drawn at another θ never lands, so p̂ is read below the
    # value, never at the jump (issue #124); the critical value accepts exactly what
    # p̂ > α accepts, for counts the calibration saw and counts it did not
    model = fab.examples.Counting()
    statistic = model.statistic()
    theta = model.prior.sample(300, rng=0)
    grid = fab.Grid(np.linspace(0.5, 4.5, 9)[:, None])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator = fab.Calibrator(statistic, random_state=2)
        calibrator.fit(theta, model.simulate(theta, rng=1))
        cutoffs = calibrator.critical_values(grid.points, [0.68, 0.9, 0.95])
        counts = np.arange(80.0)[:, None]  # the calibration saw few of them
        pvalues = calibrator.pvalues(grid, counts).values
    t = statistic.grid(grid, counts)
    at_jump = calibrator._method.pvalues(t.ravel(), np.tile(grid.points, (80, 1))).reshape(t.shape)
    # Ĝ is non-increasing, so reading it below t never lowers p̂; read at the jump it
    # would equal it everywhere
    assert (pvalues >= at_jump).all()
    assert (pvalues > at_jump).any()
    for j, level in enumerate([0.68, 0.9, 0.95]):
        np.testing.assert_array_equal(pvalues > 1 - level, t <= cutoffs[:, j])


@pytest.mark.parametrize("levels", [0.9, None])
def test_fit_statistics_of_a_discrete_statistic_warns_that_it_cannot_place_its_values(levels):
    # "quantile" with levels, "pvalue" without
    statistic = fab.Statistic(lambda theta, x: x[:, 0], discrete=True)
    calibrator = fab.Calibrator(statistic, levels=levels, estimator=QUICK if levels else None)
    with pytest.warns(fab.CalibrationWarning, match="cannot be placed relative to them"):
        calibrator.fit_statistics(THETA, X[:, 0])
