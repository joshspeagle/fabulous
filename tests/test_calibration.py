import pickle
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.utils.estimator_checks import check_estimator

import fabulous as fab
from fabulous.calibration.backends import NeuralQuantile
from tests.calibration_cases import INSIDE, THETA, X, _fit, _Level


@pytest.mark.parametrize(
    "method", ["quantile", "pvalue", "quantile_conformal", "marginal_conformal", "partition"]
)
def test_critical_values_increase_with_the_level_and_have_one_column_per_level(method):
    calibrator = _fit(method)
    values = calibrator.critical_values(INSIDE, [0.68, 0.9])
    assert values.shape == (3, 2)
    assert (values[:, 0] <= values[:, 1]).all()
    np.testing.assert_array_equal(calibrator.critical_values(INSIDE, 0.9), values[:, 1])


class _Failing(_Level):
    def fit(self, theta, t):
        raise RuntimeError("the estimator failed")


def test_a_refit_that_fails_leaves_the_fitted_calibrator_as_it_was():
    calibrator = _fit("quantile")
    before = calibrator.critical_values(INSIDE, [0.68, 0.9])
    calibrator.estimator = _Failing()
    with pytest.raises(RuntimeError, match="the estimator failed"):
        calibrator.fit(THETA[:100], X[:100])
    np.testing.assert_array_equal(calibrator.critical_values(INSIDE, [0.68, 0.9]), before)
    assert calibrator.n_calibration_ == len(THETA)


@pytest.mark.parametrize(
    "method", ["quantile", "pvalue", "quantile_conformal", "marginal_conformal", "partition"]
)
def test_a_fitted_calibrator_round_trips_through_pickle(method):
    calibrator = _fit(method)
    restored = pickle.loads(pickle.dumps(calibrator))
    np.testing.assert_array_equal(
        restored.critical_values(INSIDE, [0.68, 0.9]),
        calibrator.critical_values(INSIDE, [0.68, 0.9]),
    )


def test_fits_with_one_seed_are_identical():
    first, second = _fit("pvalue"), _fit("pvalue")
    np.testing.assert_array_equal(
        first.critical_values(INSIDE, 0.9), second.critical_values(INSIDE, 0.9)
    )


def _first_coordinates(theta, x):
    # defined for θ and x of any width, as scikit-learn's checks pass them
    return (x.reshape(len(x), -1)[:, 0] - theta[:, 0]) ** 2


def test_the_calibrator_passes_scikit_learns_estimator_checks():
    expected = {
        "check_fit_score_takes_y": "the second argument is x, the observations",
        "check_fit1d": "a 1-D theta holds the values of one parameter",
        "check_n_features_in_after_fitting": "it gives score the observations as y, not x",
    }
    results = check_estimator(
        fab.Calibrator(fab.Statistic(_first_coordinates), method="marginal_conformal", levels=0.5),
        expected_failed_checks=expected,
        on_skip=None,
        on_fail=None,
    )
    missed = {
        result["check_name"]: str(result["exception"])
        for result in results
        if result["status"] not in ("passed", "skipped")
    }
    assert set(missed) == set(expected), missed


def test_a_clone_keeps_the_statistic_and_refits_with_new_parameters():
    # a randomized statistic must be the same object at calibration and at inference, so
    # a clone that copied it would refuse its own statistic
    model = fab.examples.GaussianMean()
    waldo = fab.Waldo(model.posterior, n_samples=50)
    calibrator = fab.Calibrator(waldo, method="marginal_conformal")
    copy = clone(calibrator).set_params(method="partition")
    assert copy.statistic is waldo
    theta = model.prior.sample(1000, rng=0)
    t = waldo.paired(theta, model.simulate(theta, rng=1), rng=2)
    assert copy.fit_statistics(theta, t).method_ == "partition"
    assert not hasattr(calibrator, "method_")


def test_a_generator_random_state_is_drawn_from_by_each_fit_and_copied_by_clone():
    def cutoffs(calibrator):
        calibrator.fit_statistics(THETA[:2000], X[:2000, 0] ** 2)
        return calibrator.critical_values(THETA[:20], 0.9)

    drawn = fab.Calibrator(method="partition", levels=0.9, random_state=np.random.default_rng(3))
    copy = clone(drawn)
    first = cutoffs(drawn)
    assert not np.array_equal(first, cutoffs(drawn))
    np.testing.assert_array_equal(first, cutoffs(copy))
    with pytest.raises(TypeError, match=r"random_state must be a numpy\.random\.Generator"):
        fab.Calibrator(method="partition", random_state=0.5).fit_statistics(THETA, X[:, 0])


def test_parameters_set_after_construction_take_effect_at_fit():
    calibrator = _fit("quantile")
    calibrator.set_params(method="marginal_conformal", estimator=None).fit(THETA, X)
    assert calibrator.method_ == "marginal_conformal"
    assert calibrator.levels_.tolist() == [0.68, 0.9]


def test_inference_uses_the_fitted_statistic_and_method_until_the_next_fit():
    calibrator = _fit("partition")
    grid = fab.Grid.regular([-4, 4], 41)
    before = calibrator.pvalues(grid, X[:5]).values
    other = fab.Statistic(lambda theta, x: np.zeros(len(x)))
    calibrator.set_params(statistic=other, method="quantile", levels=0.5)
    np.testing.assert_array_equal(calibrator.pvalues(grid, X[:5]).values, before)


@pytest.mark.parametrize(
    ("estimator", "n", "message"),
    [
        # the default network, which fits 100 pairs in its 100 epochs where the quick one's
        # 10 steps would leave too many above its fit and warn of that first
        (NeuralQuantile(), 100, "few"),
        (DummyRegressor(strategy="quantile", quantile=0.5), len(THETA), "too low at some θ"),
    ],
)
def test_a_refit_whose_warning_raises_leaves_the_fitted_calibrator_as_it_was(estimator, n, message):
    calibrator = _fit("quantile")
    before = calibrator.critical_values(INSIDE, [0.68, 0.9])
    with warnings.catch_warnings():
        warnings.simplefilter("error", fab.CalibrationWarning)
        with pytest.raises(fab.CalibrationWarning, match=message):
            calibrator.set_params(estimator=estimator).fit(THETA[:n], X[:n])
    assert calibrator.n_calibration_ == len(THETA)
    np.testing.assert_array_equal(calibrator.critical_values(INSIDE, [0.68, 0.9]), before)


def test_a_clone_shares_a_posterior_without_copying_it():
    class Uncopyable:
        # a posterior that cannot be deep-copied, as a model holding a resource
        log_prob = staticmethod(fab.examples.GaussianMean().posterior.log_prob)

        def __deepcopy__(self, memo):
            raise AssertionError("the posterior was copied")

    posterior = Uncopyable()
    assert clone(fab.Calibrator(posterior, levels=0.9)).statistic is posterior
