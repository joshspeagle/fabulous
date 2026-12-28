import pickle
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import fabulous as fab
from fabulous.calibration import _quantile, backends

MODEL = fab.examples.Heteroscedastic(1)
THETA = MODEL.prior.sample(2000, rng=0)
T = MODEL.evaluate(THETA, MODEL.simulate(THETA, rng=1))
INSIDE = np.array([[-3.0], [0.0], [2.5]])

# small learners: the contract, not the accuracy, is under test
QUANTILE = {
    "catboost": lambda: backends.catboost_quantile(iterations=50),
    "torch": lambda: backends.NeuralQuantile(epochs=3),
}


@pytest.fixture(scope="module", params=["catboost", "torch", "monotone", "network"])
def fitted(request):
    if request.param in ("catboost", "monotone"):
        pytest.importorskip("catboost")
    if request.param == "monotone":
        calibrator = fab.Calibrator(
            method="pvalue", estimator=backends.catboost_monotone(iterations=50), random_state=2
        )
    elif request.param == "network":
        calibrator = fab.Calibrator(
            method="pvalue", estimator=backends.NeuralMonotone(epochs=3), random_state=2
        )
    else:
        calibrator = fab.Calibrator(
            levels=[0.68, 0.9], estimator=QUANTILE[request.param](), random_state=2
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)  # the budget warning
        return calibrator.fit_statistics(THETA, T)


def test_a_back_end_gives_critical_values_increasing_in_the_level(fitted):
    values = fitted.critical_values(INSIDE, [0.68, 0.9])
    assert values.shape == (3, 2)
    assert np.isfinite(values).all()
    assert (values[:, 1] >= values[:, 0]).all()


def test_a_back_end_fit_is_reproduced_by_a_clone_and_survives_pickle(fitted):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        again = clone(fitted).fit_statistics(THETA, T)
    restored = pickle.loads(pickle.dumps(fitted))
    expected = fitted.critical_values(INSIDE, [0.68, 0.9])
    np.testing.assert_array_equal(again.critical_values(INSIDE, [0.68, 0.9]), expected)
    np.testing.assert_array_equal(restored.critical_values(INSIDE, [0.68, 0.9]), expected)


def test_the_catboost_classifier_is_monotone_in_the_cutoff():
    pytest.importorskip("catboost")
    model = backends.catboost_monotone(iterations=50, random_state=0)
    features = np.column_stack([np.tile(np.linspace(0, 10, 50), 40), np.repeat(THETA[:40], 50)])
    labels = (np.repeat(T[:40], 50) >= features[:, 0]).astype(int)
    survival = model.fit(features, labels).predict_proba(features)[:, 1].reshape(40, 50)
    assert (np.diff(survival, axis=1) <= 0).all()


def test_the_neural_classifier_is_monotone_in_the_cutoff_at_every_parameter():
    # Ĝ is non-increasing in τ by construction, for any weights: here after a short fit,
    # on a grid of τ that extends past the training cutoffs at both ends
    features = np.column_stack([np.tile(np.linspace(0, 10, 50), 40), np.repeat(THETA[:40], 50)])
    labels = (np.repeat(T[:40], 50) >= features[:, 0]).astype(int)
    model = backends.NeuralMonotone(epochs=3, random_state=0).fit(features, labels)
    grid = np.column_stack([np.tile(np.linspace(-5, 20, 200), 40), np.repeat(THETA[:40], 200)])
    survival = model.predict_proba(grid)[:, 1].reshape(40, 200)
    assert (np.diff(survival, axis=1) <= 0).all()


def test_the_neural_classifier_validates_its_settings_and_labels():
    features = np.column_stack([np.linspace(0, 1, 20), np.zeros(20)])
    labels = np.r_[np.ones(10), np.zeros(10)]
    with pytest.raises(ValueError, match="epochs must be a positive integer"):
        backends.NeuralMonotone(epochs=0).fit(features, labels)
    with pytest.raises(ValueError, match=r"average must be in \[0, 1\)"):
        backends.NeuralMonotone(average=1.0).fit(features, labels)
    with pytest.raises(ValueError, match="y must be 20 labels, each 0 or 1"):
        backends.NeuralMonotone().fit(features, labels * 2)
    with pytest.raises(ValueError, match="X must have the cutoff and at least one parameter"):
        backends.NeuralMonotone().fit(features[:, :1], labels)
    for options, message in [
        ({"width": 0.0}, r"width must be in \(0, ∞\)"),
        ({"learning_rate": 0.0}, r"learning_rate must be in \(0, ∞\)"),
        ({"weight_decay": -1.0}, r"weight_decay must be in \[0, ∞\)"),
        ({"validation_fraction": 2.0}, r"validation_fraction must be in \(0, 1\) or None"),
    ]:
        with pytest.raises(ValueError, match=message):
            backends.NeuralMonotone(**options).fit(features, labels)
    with pytest.raises(ValueError, match="X_val and y_val must be given together"):
        backends.NeuralMonotone().fit(features, labels, y_val=labels)


def test_the_neural_classifier_raises_when_its_fit_diverges():
    # regression: a NaN Ĝ failed every comparison, so the sets were silently near empty
    features = np.column_stack([np.tile(np.linspace(0, 10, 50), 40), np.repeat(THETA[:40], 50)])
    labels = (np.repeat(T[:40], 50) >= features[:, 0]).astype(int)
    with pytest.raises(ValueError, match="the fit diverged"):
        backends.NeuralMonotone(learning_rate=1e300, epochs=3, random_state=0).fit(features, labels)


def test_the_neural_classifier_maps_tied_cutoffs_the_same_at_any_offset():
    # regression: a tie break of 10⁻¹² per point vanished in the rounding of cutoffs near
    # 10⁶, so the map from τ to z, and the fit, depended on the statistic's location
    tau = np.repeat([0.0, 1.0, 2.0], 100)
    for offset in (0.0, 1e6):
        features = np.column_stack([tau + offset, np.zeros(300)])
        model = backends.NeuralMonotone(epochs=1, random_state=0).fit(features, tau > 0)
        assert (np.diff(model.cutoff_points_) > 0).all()


def test_the_neural_classifier_stops_early_on_held_out_pairs():
    # the calibrator holds out whole pairs (DECISIONS #58): with patience 1 the fit
    # stops before its 200 epochs
    calibrator = fab.Calibrator(
        method="pvalue", estimator=backends.NeuralMonotone(epochs=200, patience=1), random_state=2
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator.fit_statistics(THETA, T)
    model = calibrator._method.model
    assert model.epochs_ < 200


def _seeds(estimator):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator = fab.Calibrator(method="pvalue", estimator=estimator, random_state=2)
        model = calibrator.fit_statistics(THETA, T)._method.model
    return {key: value for key, value in model.get_params().items() if "random_state" in key}


def test_an_unseeded_learner_is_seeded_by_the_calibrator_and_a_seeded_one_is_kept():
    pytest.importorskip("catboost")
    # CatBoost leaves an unset random_state out of get_params; a pipeline nests it
    estimator = backends.catboost_monotone(iterations=5)
    assert isinstance(_seeds(estimator)["random_state"], int)
    assert _seeds(estimator) == _seeds(estimator)
    assert "random_state" not in estimator.get_params()  # the user's estimator is unchanged
    assert _seeds(backends.catboost_monotone(iterations=5, random_state=7)) == {"random_state": 7}
    pipeline = make_pipeline(StandardScaler(), backends.catboost_monotone(iterations=5))
    assert isinstance(_seeds(pipeline)["catboostclassifier__random_state"], int)


def test_neural_quantile_extrapolates_as_a_constant_beyond_its_training_range():
    model = backends.NeuralQuantile(0.9, epochs=2, random_state=0).fit(THETA, T)
    edge = model.predict(np.array([[THETA.max()], [THETA.max() + 3.0]]))
    assert edge[0] == edge[1]


def test_neural_quantile_leaves_its_level_of_the_training_statistics_at_or_below_its_fit():
    # the pinball loss's first-order condition, which the averaged weights of a short fit
    # miss without the intercept's shift; the shift puts one statistic at the fit, where
    # rounding may move it to either side, hence one pair's slack
    model = backends.NeuralQuantile(0.9, epochs=2, random_state=0).fit(THETA, T)
    fitted, slack = model.predict(THETA), 1 / len(T)
    assert np.mean(T < fitted) - slack <= 0.9 <= np.mean(T <= fitted) + slack


@pytest.mark.parametrize(("n", "batch_size"), [(2000, 64), (3000, 94)])
def test_neural_quantile_grows_its_minibatch_and_step_past_2048_pairs(n, batch_size):
    # the default is lf2i's network up to 2,048 pairs, and beyond, minibatches of ⌈n / 32⌉
    # and a learning rate √(batch_size / 64) times 10⁻³ (DECISIONS #79)
    theta, t = np.resize(THETA, (n, 1)), np.resize(T, n)
    default = backends.NeuralQuantile(0.9, epochs=1, random_state=0).fit(theta, t)
    fixed = backends.NeuralQuantile(
        0.9,
        epochs=1,
        batch_size=batch_size,
        learning_rate=1e-3 * np.sqrt(batch_size / 64),
        random_state=0,
    )
    np.testing.assert_array_equal(default.predict(THETA), fixed.fit(theta, t).predict(THETA))


def test_catboost_options_may_use_its_synonyms_and_its_own_seed_name():
    pytest.importorskip("catboost")
    # CatBoost refuses two synonyms of one option, so the defaults must not add one
    options = {"n_estimators": 5, "max_depth": 2, "logging_level": "Silent", "random_seed": 7}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator = fab.Calibrator(
            levels=0.9, estimator=backends.catboost_quantile(**options), random_state=2
        ).fit_statistics(THETA, T)
    assert calibrator._method.models[0].get_params()["random_seed"] == 7


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"quantile": 1.5}, "quantile must be"),
        ({"batch_size": 0}, "batch_size must be a positive integer"),
        ({"hidden": (64, 0)}, r"hidden\[1\] must be a positive integer"),
        ({"average": 1.0}, r"average must be in \[0, 1\)"),
        ({"folds": 2001}, "folds must be at most the 2000 rows of X"),
    ],
)
def test_neural_quantile_validates_its_options(options, message):
    with pytest.raises(ValueError, match=message):
        backends.NeuralQuantile(**options).fit(THETA, T)
    with pytest.raises(ValueError, match=r"y must have shape \(2000,\)"):
        backends.NeuralQuantile().fit(THETA, T[:10])


def test_neural_quantile_with_folds_predicts_the_mean_of_its_fold_networks():
    model = backends.NeuralQuantile(0.9, epochs=2, folds=3, random_state=0).fit(THETA, T)
    assert len(model.networks_) == 3
    each = []
    for network in model.networks_:
        model_one = clone(model).set_params(folds=1)
        model_one.scaler_, model_one.networks_ = model.scaler_, [network]
        each.append(model_one.predict(INSIDE))
    np.testing.assert_allclose(model.predict(INSIDE), np.mean(each, axis=0), rtol=1e-15)
    assert np.ptp(each, axis=0).min() > 0  # the folds' networks differ


def test_neural_quantile_fits_a_read_only_target_without_warning():
    target = T.copy()
    target.flags.writeable = False
    with warnings.catch_warnings():
        # regression: PyTorch warned that the array is not writable (once per process)
        warnings.simplefilter("error")
        backends.NeuralQuantile(0.9, epochs=2, random_state=0).fit(THETA, target)


@pytest.mark.parametrize(
    ("method", "estimator"),
    [
        ("quantile", backends.NeuralQuantile()),
        ("quantile_conformal", backends.NeuralQuantile()),
        ("pvalue", backends.NeuralMonotone()),
    ],
)
@pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")  # few pairs, for speed
def test_the_public_learners_are_the_defaults(method, estimator):
    default = fab.Calibrator(method=method, levels=0.9, random_state=3)
    default.fit_statistics(THETA[:500], T[:500])
    given = fab.Calibrator(method=method, levels=0.9, estimator=estimator, random_state=3)
    given.fit_statistics(THETA[:500], T[:500])
    np.testing.assert_array_equal(
        given.critical_values(INSIDE, 0.9), default.critical_values(INSIDE, 0.9)
    )


def test_the_boosting_monotone_learner_validates_its_column_count():
    with pytest.raises(ValueError, match="dim must be a positive integer"):
        backends.boosting_monotone(0)


def test_a_monotone_constraint_of_the_wrong_length_is_refused_before_the_statistic_runs():
    def unevaluated(theta, x):
        raise RuntimeError("the statistic was evaluated")

    model = fab.examples.OnOff()
    theta = model.prior.sample(50, rng=0)
    calibrator = fab.Calibrator(
        fab.Statistic(unevaluated),
        method="pvalue",
        nuisance="max",
        nuisance_grid=fab.Grid.regular(model.nuisance_range, 5),
        estimator=backends.boosting_monotone(1),
    )
    with pytest.raises(ValueError, match=r"boosting_monotone\(2\) builds such a learner"):
        calibrator.fit(theta, model.simulate(theta, rng=1), theta_dim=1)


@pytest.mark.parametrize("learner", ["catboost", "torch"])
def test_quantile_critical_values_follow_an_affine_map_of_the_statistic(learner):
    # q_α(a + bT) = a + b q_α(T): regression for learners whose tolerances are absolute
    # (#101), on maps far from unit scale; the tolerance allows the float64 rounding of
    # a + b·c at a = 1e8, ε·a/c ≈ 6e-8 for cutoffs c near 0.4
    if learner == "catboost":
        pytest.importorskip("catboost")
    estimator = QUANTILE[learner]()  # "torch" is the default learner, in fewer epochs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        expected = fab.Calibrator(levels=0.9, estimator=estimator, random_state=2)
        expected.fit_statistics(THETA, T)
        expected = expected.critical_values(INSIDE, 0.9)
        for a, b in [(0.0, 1e-8), (1e8, 1.0), (-3.0, 1e8)]:
            calibrator = fab.Calibrator(levels=0.9, estimator=estimator, random_state=2)
            values = calibrator.fit_statistics(THETA, a + b * T).critical_values(INSIDE, 0.9)
            np.testing.assert_allclose((values - a) / b, expected, rtol=1e-6)


def test_a_catboost_quantile_loss_given_as_its_objective_is_set_to_each_level():
    catboost = pytest.importorskip("catboost")
    # CatBoost takes objective as a synonym of loss_function; the level is set where given
    model = _quantile._quantile_learner(
        catboost.CatBoostRegressor(objective="Quantile:alpha=0.9"), 0.68
    )
    assert model.get_params()["objective"] == "Quantile:alpha=0.68"
