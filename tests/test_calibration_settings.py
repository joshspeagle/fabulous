import warnings

import numpy as np
import pytest
import torch
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    VotingRegressor,
)
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import QuantileRegressor

import fabulous as fab
from fabulous.calibration.backends import NeuralQuantile
from tests.calibration_cases import (
    INSIDE,
    QUICK,
    STATISTIC,
    THETA,
    X,
    _fit,
    _squared_distance,
    _uniform,
)


def _unevaluated(theta, x):
    raise RuntimeError("the statistic was evaluated")


def test_auto_is_quantile_with_levels_and_pvalue_without():
    assert (
        fab.Calibrator(STATISTIC, levels=0.9, estimator=QUICK).fit(THETA, X).method_ == "quantile"
    )
    assert fab.Calibrator(STATISTIC).fit(THETA, X).method_ == "pvalue"


@pytest.mark.parametrize("method", ["quantile", "quantile_conformal"])
def test_a_quantile_calibrator_refuses_unfitted_levels_and_pvalues(method):
    calibrator = _fit(method)
    with pytest.raises(ValueError, match=r"level 0\.95 was not fitted; .* levels 0\.68, 0\.9"):
        calibrator.critical_values(INSIDE, [0.9, 0.95])
    with pytest.raises(TypeError, match="not p-values"):
        calibrator.pvalues(fab.Grid.regular([-4, 4], 9), X[:2])


@pytest.mark.parametrize("method", ["pvalue", "quantile"])
def test_a_calibrator_fitted_at_one_level_takes_it_when_none_is_given(method):
    calibrator, grid = _fit(method, levels=0.9), fab.Grid.regular([-4, 4], 9)
    np.testing.assert_array_equal(
        calibrator.critical_values(INSIDE), calibrator.critical_values(INSIDE, 0.9)
    )
    np.testing.assert_array_equal(
        calibrator.contains(INSIDE, X[:3]), calibrator.contains(INSIDE, X[:3], 0.9)
    )
    np.testing.assert_array_equal(
        calibrator.confidence_sets(grid, X[:2]).mask,
        calibrator.confidence_sets(grid, X[:2], 0.9).mask,
    )
    for levels, fitted in [((0.68, 0.9), r"at \[0\.68, 0\.9\]"), (None, "without levels")]:
        several = fab.Calibrator(method="marginal_conformal", levels=levels)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", fab.CalibrationWarning)  # the budget warning
            several.fit_statistics(_uniform(99), np.arange(99.0))
        for name, args in [
            ("critical_values", (INSIDE,)),
            ("contains", (INSIDE, X[:3])),
            ("confidence_sets", (grid, X[:2])),
        ]:
            with pytest.raises(
                ValueError, match=f"level is required for a calibrator fitted {fitted}"
            ):
                getattr(several, name)(*args)


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ({"method": "median"}, ValueError, "method must be one of"),
        ({"method": "quantile"}, ValueError, "needs levels"),
        ({"method": "quantile_conformal"}, ValueError, "needs levels"),
        ({"levels": 1.5}, ValueError, r"levels must be a number .* in \(0, 1\)"),
        (
            {"method": "marginal_conformal", "estimator": object()},
            ValueError,
            "estimator applies .* not 'marginal_conformal'",
        ),
        ({"levels": 0.9, "estimator": object()}, TypeError, "regressor instance, got object"),
        ({"estimator": object()}, TypeError, "classifier instance, got object"),
        ({"estimator": HistGradientBoostingClassifier}, TypeError, "got HistGradientBoosting"),
        ({"levels": 0.9, "estimator": NeuralQuantile}, TypeError, "got NeuralQuantile"),
        (
            {"levels": 0.9, "estimator": GradientBoostingRegressor()},
            TypeError,
            'alpha with loss="quantile".*got GradientBoostingRegressor',
        ),
        (
            {"levels": 0.9, "estimator": HistGradientBoostingRegressor()},
            TypeError,
            "must be the quantile one; got HistGradientBoostingRegressor",
        ),
        (
            {"levels": 0.9, "estimator": DummyRegressor(strategy="median")},
            TypeError,
            "got DummyRegressor",
        ),
        (
            {
                "levels": 0.9,
                "estimator": VotingRegressor(
                    [("a", QuantileRegressor()), ("b", QuantileRegressor())]
                ),
            },
            TypeError,
            "got VotingRegressor, which holds several",
        ),
    ],
)
def test_invalid_options_raise_at_fit_before_the_statistic_runs(arguments, error, message):
    calibrator = fab.Calibrator(fab.Statistic(_unevaluated), **arguments)
    with pytest.raises(error, match=message):
        calibrator.fit(THETA, X)


def test_fit_and_inputs_are_validated():
    with pytest.raises(TypeError, match="no statistic"):
        fab.Calibrator(method="marginal_conformal").fit(THETA, X)
    with pytest.raises(NotFittedError, match="not fitted; call fit or fit_statistics first"):
        fab.Calibrator(STATISTIC).critical_values(INSIDE, 0.9)
    with pytest.raises(ValueError, match=r"t must have shape \(4000,\)"):
        fab.Calibrator(STATISTIC).fit_statistics(THETA, X)
    with pytest.raises(ValueError, match="NaN at pair 1"):
        fab.Calibrator(method="marginal_conformal").fit_statistics(_uniform(3), [0.0, np.nan, 1.0])
    with pytest.raises(ValueError, match=r"theta must have shape \(n, 1\)"):
        _fit("marginal_conformal").critical_values([[0.0, 1.0]], 0.9)
    with pytest.raises(ValueError, match="at least two distinct parameter values, got 1"):
        fab.Calibrator(method="marginal_conformal").fit_statistics([[0.5], [0.5]], [1.0, 2.0])


def test_the_fitted_levels_are_read_only():
    with pytest.raises(ValueError, match="read-only"):
        _fit("quantile").levels_[0] = 0.99


def test_a_posterior_stands_for_its_log_posterior_statistic():
    model = fab.examples.GaussianMean()
    theta = model.prior.sample(2000, rng=0)
    x = model.simulate(theta, rng=1)
    grid = fab.Grid.regular([-4, 4], 41)
    wrapped = fab.Calibrator(fab.LogPosterior(model.posterior), method="marginal_conformal")
    direct = fab.Calibrator(model.posterior, method="marginal_conformal").fit(theta, x)
    assert isinstance(direct.statistic_, fab.LogPosterior)
    np.testing.assert_array_equal(
        direct.pvalues(grid, x[:5]).values, wrapped.fit(theta, x).pvalues(grid, x[:5]).values
    )


def test_a_plain_function_is_refused_naming_the_wrappers():
    calibrator = fab.Calibrator(_squared_distance)
    with pytest.raises(TypeError, match=r"fab\.Statistic\(fn\).*fab\.LogPosterior\(model\)"):
        calibrator.fit(THETA, X)


def test_an_unconditional_distribution_is_refused_with_the_calibrators_message():
    calibrator = fab.Calibrator(torch.distributions.Normal(0.0, 1.0))
    with pytest.raises(TypeError, match=r"statistic must be.*got Normal"):
        calibrator.fit(THETA, X)
