import functools
import pickle
import warnings

import numpy as np
import pytest
from sklearn.base import clone

import fabulous as fab

backends = pytest.importorskip("fabulous.calibration.backends")

MODEL = fab.examples.Heteroscedastic(1)
THETA = MODEL.prior.sample(2000, rng=0)
T = MODEL.evaluate(MODEL.simulate(THETA, rng=1), THETA)
INSIDE = np.array([[-3.0], [0.0], [2.5]])

# small learners: the contract, not the accuracy, is under test
QUANTILE = {
    "catboost": functools.partial(backends.CatBoostQuantile, iterations=50),
    "torch": functools.partial(backends.NeuralQuantile, epochs=3),
}


@pytest.fixture(params=["catboost", "torch", "monotone"])
def fitted(request):
    pytest.importorskip("catboost" if request.param == "monotone" else request.param)
    calibrator = (
        fab.Calibrator(method="pvalue", estimator=backends.CatBoostMonotone(iterations=50))
        if request.param == "monotone"
        else fab.Calibrator(levels=[0.68, 0.9], estimator=QUANTILE[request.param])
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)  # the budget warning
        return calibrator.fit_statistics(THETA, T, rng=2)


def test_a_back_end_gives_critical_values_increasing_in_the_level(fitted):
    values = fitted.critical_values(INSIDE, [0.68, 0.9])
    assert values.shape == (3, 2)
    assert np.isfinite(values).all()
    assert (values[:, 1] >= values[:, 0]).all()


def test_a_back_end_fit_is_reproduced_by_its_rng_and_survives_pickle(fitted):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        again = fab.Calibrator(
            method=fitted.method, levels=fitted.levels, estimator=fitted.estimator
        ).fit_statistics(THETA, T, rng=2)
    restored = pickle.loads(pickle.dumps(fitted))
    expected = fitted.critical_values(INSIDE, [0.68, 0.9])
    np.testing.assert_array_equal(again.critical_values(INSIDE, [0.68, 0.9]), expected)
    np.testing.assert_array_equal(restored.critical_values(INSIDE, [0.68, 0.9]), expected)


def test_the_catboost_classifier_is_monotone_in_the_cutoff():
    pytest.importorskip("catboost")
    model = backends.CatBoostMonotone(iterations=50, random_state=0)
    features = np.column_stack([np.tile(np.linspace(0, 10, 50), 40), np.repeat(THETA[:40], 50)])
    labels = (np.repeat(T[:40], 50) >= features[:, 0]).astype(int)
    survival = model.fit(features, labels).predict_proba(features)[:, 1].reshape(40, 50)
    assert (np.diff(survival, axis=1) <= 0).all()


def test_an_unseeded_learner_is_seeded_from_the_rng_and_a_seeded_one_is_kept():
    pytest.importorskip("catboost")
    estimator = backends.CatBoostMonotone(iterations=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator = fab.Calibrator(method="pvalue", estimator=estimator)
        seed = calibrator.fit_statistics(THETA, T, rng=2)._method.model.random_state
        kept = clone(estimator).set_params(random_state=7)
        calibrator = fab.Calibrator(method="pvalue", estimator=kept).fit_statistics(THETA, T)
    assert isinstance(seed, int)
    assert calibrator._method.model.random_state == 7
    assert estimator.random_state is None  # the user's estimator is not modified


def test_neural_quantile_extrapolates_as_a_constant_beyond_its_training_range():
    pytest.importorskip("torch")
    model = backends.NeuralQuantile(0.9, epochs=2, random_state=0).fit(THETA, T)
    edge = model.predict(np.array([[THETA.max()], [THETA.max() + 3.0]]))
    assert edge[0] == edge[1]
