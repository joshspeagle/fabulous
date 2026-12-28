import tracemalloc
import warnings

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

import fabulous as fab
from fabulous.calibration.backends import NeuralMonotone
from tests.calibration_cases import INSIDE, QUICK, STATISTIC, THETA, X, _fit, _squared_distance


def test_critical_values_are_learned_once_per_distinct_theta(monkeypatch):
    calibrator = _fit("quantile")
    learned = calibrator._method.critical_values
    rows = []

    def counted(points, levels):
        rows.append(len(points))
        return learned(points, levels)

    monkeypatch.setattr(calibrator._method, "critical_values", counted)
    repeated = INSIDE[[2, 0, 1, 0, 2, 2]]
    values = calibrator.critical_values(repeated, [0.68, 0.9])
    assert rows == [len(INSIDE)]
    np.testing.assert_array_equal(
        values, calibrator.critical_values(INSIDE, [0.68, 0.9])[[2, 0, 1, 0, 2, 2]]
    )


def test_the_default_network_is_evaluated_once_at_each_grid_point():
    calibrator = _fit("pvalue", estimator=NeuralMonotone(epochs=1))
    grid = fab.Grid.regular([-4, 4], 1024)  # two of the network's blocks, without padding
    rows = []
    network = calibrator._method.model.network_
    network.register_forward_pre_hook(lambda module, inputs: rows.append(len(inputs[0])))
    calibrator.pvalues(grid, X[:20])
    assert sum(rows) == len(grid)


@pytest.mark.parametrize("randomize", [False, True])
def test_the_partition_is_evaluated_once_at_each_grid_point(randomize):
    calibrator = _fit("partition")
    tree, rows = calibrator._method.tree, []
    cells = tree.apply

    def counted(points):
        rows.append(len(points))
        return cells(points)

    tree.apply = counted
    calibrator.pvalues(fab.Grid.regular([-4, 4], 1000), X[:20], randomize=randomize, rng=0)
    assert sum(rows) == 1000


def _peak(call):
    tracemalloc.start()
    try:
        result = call()
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize(
    ("method", "discrete"),
    [("pvalue", False), ("pvalue", True), ("marginal_conformal", False), ("partition", False)],
)
def test_calibration_adds_little_more_than_its_result_to_the_memory_of_the_statistic(
    method, discrete
):
    statistic = fab.Statistic(_squared_distance, discrete=discrete)
    quick = NeuralMonotone(epochs=1) if method == "pvalue" else None
    calibrator = fab.Calibrator(statistic, method=method, estimator=quick, random_state=2)
    calibrator.fit(THETA, X)
    grid, x = fab.Grid.regular([-4, 4], 1000), X[:1000]
    # one observation per batch, so that the statistic's own temporary arrays are small
    options = {"batch_size": len(grid)}
    _, alone = _peak(lambda: statistic.grid(grid, x, **options))
    pvalues, total = _peak(lambda: calibrator.pvalues(grid, x, **options))
    # the margin, a quarter of the result's 8 MB, is four arrays of a block's 2¹⁶ pairs; a
    # parameter tiled for each observation, or a copy of the result, takes 8 MB. PyTorch's
    # memory, about 3 MB, is not counted
    assert total - alone < 1.25 * pvalues.values.nbytes


def test_critical_values_over_a_nuisance_grid_hold_a_few_of_its_pairs_at_once():
    model = fab.examples.OnOff()
    theta = model.prior.sample(2000, rng=0)
    calibrator = fab.Calibrator(
        fab.Statistic(lambda theta, x: np.abs(x[:, 0] - theta[:, 0])),
        method="partition",
        nuisance_grid=fab.Grid.regular(model.nuisance_range, 1000),
        random_state=2,
    ).fit(theta, model.simulate(theta, rng=1), theta_dim=1)
    _, peak = _peak(lambda: calibrator.critical_values(np.linspace(0.5, 4.5, 1000)[:, None], 0.9))
    assert peak < 8e6  # θ and the nuisance of the 10⁶ pairs together are 16 MB


@pytest.mark.parametrize(
    "method", ["quantile", "pvalue", "partition", "quantile_conformal", "marginal_conformal"]
)
def test_contains_agrees_with_the_membership_of_sets_and_needs_no_grid(method):
    quick = {"estimator": QUICK} if method in ("quantile", "quantile_conformal") else {}
    calibrator = fab.Calibrator(
        STATISTIC, method=method, levels=[0.68, 0.9], **quick, random_state=2
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        # a coarse grid: membership at θᵢ does not depend on it
        warnings.simplefilter("ignore", fab.GridWarning)
        calibrator.fit(THETA[:3000], X[:3000])
        theta, x = THETA[3000:3200], X[3000:3200]
        sets = calibrator.confidence_sets(fab.Grid.regular([-6, 6], 11), x, [0.68, 0.9])
        expected = sets.contains(theta, rng=3)
        inside = calibrator.contains(theta, x, [0.68, 0.9], rng=3)
        np.testing.assert_array_equal(inside, expected)
        np.testing.assert_array_equal(calibrator.contains(theta, x, 0.9, rng=3), expected[:, 1])


def test_sets_whose_levels_were_changed_refuse_a_level_that_was_not_fitted():
    calibrator = fab.Calibrator(STATISTIC, levels=[0.5, 0.9], estimator=QUICK, random_state=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        warnings.simplefilter("ignore", fab.GridWarning)
        calibrator.fit(THETA[:2000], X[:2000])
        sets = calibrator.confidence_sets(fab.Grid.regular([-6, 6], 11), X[2000:2005], [0.5, 0.9])
    sets.levels = np.array([0.7, 0.8])
    with pytest.raises(ValueError, match=r"level 0\.7 was not fitted"):
        sets.contains(THETA[2000:2005])


class _NoisyRounded(fab.Statistic):
    # a randomized statistic with ties, where the order of the draws shows
    randomized = True

    def __init__(self):
        super().__init__(_squared_distance, discrete=True)

    def _paired(self, x, theta, batch, rng):
        return np.round(np.abs(x - theta)[:, 0] + 0.3 * rng.standard_normal(len(x)))


def test_randomized_contains_draws_u_after_the_statistic_so_randomize_keeps_its_draws():
    statistic = _NoisyRounded()
    calibrator = fab.Calibrator(statistic, method="marginal_conformal", levels=0.9, random_state=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator.fit(THETA[:2000], X[:2000])
        theta, x = THETA[3000:3400], X[3000:3400]
        generator = np.random.default_rng(5)
        t = statistic.paired(theta, x, rng=generator)
        u = generator.random(len(theta))
        level = np.array([0.9])
        smoothed = calibrator.contains(theta, x, 0.9, randomize=True, rng=5)
        plain = calibrator.contains(theta, x, 0.9, rng=5)
    np.testing.assert_array_equal(smoothed, calibrator._fitted.accepts(t, theta, level, u)[0])
    np.testing.assert_array_equal(plain, calibrator._fitted.accepts(t, theta, level)[0])
    assert (smoothed != plain).any()


def test_contains_warns_on_calibration_pairs_and_refuses_unpaired_unfitted_or_bare_input():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator = fab.Calibrator(STATISTIC, levels=0.9, estimator=QUICK, random_state=2)
        calibrator.fit(THETA[:2000], X[:2000])
    with pytest.raises(ValueError, match=r"level 0\.68 was not fitted"):
        calibrator.contains(THETA[:5], X[:5], 0.68)
    with pytest.raises(ValueError, match="same number of rows"):
        calibrator.contains(THETA[:4], X[:5], 0.9)
    with pytest.warns(fab.DataReuseWarning, match="5 of 5 diagnostic"):
        calibrator.contains(THETA[:5], X[:5], 0.9)
    with pytest.raises(NotFittedError, match="not fitted"):
        fab.Calibrator(STATISTIC, levels=0.9).contains(THETA[:5], X[:5], 0.9)
    bare = fab.Calibrator(levels=0.9, estimator=QUICK).fit_statistics(
        THETA[:2000], STATISTIC.paired(THETA[:2000], X[:2000])
    )
    with pytest.raises(TypeError, match="contains evaluates the statistic"):
        bare.contains(THETA[:5], X[:5], 0.9)
