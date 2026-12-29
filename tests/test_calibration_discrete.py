import warnings

import numpy as np
import pytest

import fabulous as fab
from fabulous import _arrays
from fabulous.calibration.backends import NeuralMonotone, boosting_monotone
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
    # each cutoff is one of the values plus their tolerance, 2⁻¹⁷ of the largest of the values
    # at θ over the calibration counts, or half the gap to the next of them (#203)
    largest = np.abs(statistic.grid(grid, x)).max(axis=0)
    above = cutoffs[:, None] - law.support
    nearest = np.where(above >= 0, above, np.inf).min(axis=1)
    # with the rounding of the subtraction
    assert (nearest <= 2.0**-17 * largest * (1 + 1e-9)).all()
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


def test_discrete_pvalues_do_not_change_with_the_blocks_they_are_computed_in(monkeypatch):
    model = fab.examples.OnOff()
    parameters = model.prior.sample(500, rng=0)
    counts = model.simulate(parameters, rng=1)
    calibrator = fab.Calibrator(
        model.statistic(),
        estimator=NeuralMonotone(epochs=1),
        nuisance_grid=fab.Grid.regular(model.nuisance_range, 5),
        random_state=2,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator.fit(parameters, counts, theta_dim=1)
        # each θ twice, out of order, as in paired diagnostics
        theta = np.random.default_rng(3).permutation(np.repeat(np.linspace(0, 5, 11), 2))[:, None]
        t = model.statistic().grid(theta, counts[:30])
        whole = calibrator._pvalues_at(t, theta)
        monkeypatch.setattr(_arrays, "BLOCK_ENTRIES", 500 * 3)  # three θ per block
        blocked = calibrator._pvalues_at(t, theta)
    # not bitwise, for the reason of the blocks of "pvalue" critical values (#152)
    np.testing.assert_allclose(blocked, whole, rtol=1e-9)
    assert len(np.unique(whole)) > 100


def test_a_classifier_is_evaluated_at_the_points_of_a_discrete_statistic_together():
    # one call for the 1,000 pairs, whose θ are searched in blocks of 2¹⁶ / 4,000
    statistic = fab.Statistic(lambda theta, x: np.round(np.abs(x - theta))[:, 0], discrete=True)
    calibrator = fab.Calibrator(
        statistic, estimator=boosting_monotone(1, max_iter=5), random_state=2
    ).fit(THETA, X)
    model, rows = calibrator._method.model, []
    evaluate = model.predict_proba

    def counted(features):
        rows.append(len(features))
        return evaluate(features)

    model.predict_proba = counted
    calibrator.contains(THETA[:1000] + 0.01, X[:1000], 0.9)
    assert rows == [1000]


@pytest.mark.parametrize("levels", [0.9, None])
def test_fit_statistics_of_a_discrete_statistic_warns_that_it_cannot_place_its_values(levels):
    # "quantile" with levels, "pvalue" without
    statistic = fab.Statistic(lambda theta, x: x[:, 0], discrete=True)
    calibrator = fab.Calibrator(statistic, levels=levels, estimator=QUICK if levels else None)
    with pytest.warns(fab.CalibrationWarning, match="cannot be placed relative to them"):
        calibrator.fit_statistics(THETA, X[:, 0])
