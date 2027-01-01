"""The score of a calibrator, by which scikit-learn's model selection compares learners."""

import itertools
import warnings

import numpy as np
import pytest
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.model_selection import GridSearchCV, KFold, learning_curve

import fabulous as fab
from fabulous.calibration.backends import boosting_monotone, boosting_quantile
from tests import exact_coverage
from tests.calibration_cases import MODEL, QUICK, STATISTIC, THETA, X

HELD_OUT = MODEL.prior.sample(2000, rng=3)
HELD_OUT_X = MODEL.simulate(HELD_OUT, rng=4)


def _marginal(levels):
    calibrator = fab.Calibrator(STATISTIC, method="marginal_conformal", levels=levels)
    return calibrator.fit(THETA, X)


@pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")
@pytest.mark.filterwarnings("error::fabulous.DataReuseWarning")
@pytest.mark.parametrize(
    ("method", "levels", "options"),
    [
        ("quantile", 0.9, {"estimator": boosting_quantile(max_iter=20)}),
        ("quantile_conformal", 0.9, {"estimator": DummyRegressor(strategy="quantile")}),
        ("pvalue", None, {"estimator": boosting_monotone(1, max_iter=20)}),
        ("marginal_conformal", None, {}),
        ("partition", None, {}),
    ],
)
def test_a_search_needs_no_scoring_and_gives_no_reuse_warning(method, levels, options):
    calibrator = fab.Calibrator(STATISTIC, method=method, levels=levels, **options)
    search = GridSearchCV(calibrator, {"random_state": [0, 1]}, cv=2, error_score="raise")
    search.fit(THETA[:900], X[:900])
    assert (search.cv_results_["mean_test_score"] < 0).all()


def test_a_search_finds_the_better_setting_of_a_learner():
    calibrator = fab.Calibrator(STATISTIC, levels=0.9, estimator=QUICK, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        search = GridSearchCV(calibrator, {"estimator__epochs": [1, 10]}, cv=2)
        search.fit(THETA[:2000], X[:2000])
    assert search.best_params_ == {"estimator__epochs": 10}
    assert calibrator.estimator.epochs == QUICK.epochs


def test_the_score_is_the_negative_mean_pinball_loss_on_the_normal_scores():
    # the cutoffs at 0.5 and 0.75 are 10 and 15 at every θ, and the statistics held out are
    # 0, 10, 20 and +inf, which counts as the largest finite score plus one
    statistic = fab.Statistic(lambda theta, x: x[:, 0])
    calibrator = fab.Calibrator(statistic, method="marginal_conformal", levels=[0.5, 0.75])
    calibrator.fit(np.linspace(0, 1, 19)[:, None], np.arange(1.0, 20)[:, None])
    top = stats.norm.ppf(5 / 6)
    t, cutoffs = np.array([-top, 0, top, top + 1]), np.array([0, top / 2])
    error = t[:, None] - cutoffs
    loss = np.where(error > 0, [0.5, 0.75], [-0.5, -0.25]) * error
    held_out = np.array([[0.0], [10.0], [20.0], [np.inf]])
    score = calibrator.score(np.array([[0.1], [0.2], [0.3], [0.4]]), held_out)
    assert score == pytest.approx(-loss.mean(), rel=1e-12)
    with pytest.raises(ValueError, match="at least one finite statistic"):
        calibrator.score([[0.5]], [[np.inf]])


@pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")
def test_without_levels_the_score_is_that_at_the_level_of_the_budget_warning():
    assert _marginal(None).score(HELD_OUT, HELD_OUT_X) == _marginal(0.95).score(
        HELD_OUT, HELD_OUT_X
    )


def test_the_score_is_refused_with_a_nuisance_grid_and_takes_the_columns_of_the_fit():
    model = fab.examples.OnOff()
    parameters = model.prior.sample(2000, rng=0)
    x = model.simulate(parameters, rng=1)
    options = {"method": "partition", "levels": 0.68, "random_state": 0}
    calibrator = fab.Calibrator(model.statistic(), nuisance_grid=[[0.8], [1.2]], **options)
    with pytest.raises(ValueError, match="largest over the nuisance parameters"):
        calibrator.fit(parameters, x).score(parameters[:, :1], x)
    calibrator = fab.Calibrator(model.statistic(), nuisance="average", **options)
    calibrator.fit(parameters[:1000], x[:1000], theta_dim=1)
    with_nuisance = calibrator.score(parameters[1000:], x[1000:])
    assert with_nuisance == calibrator.score(parameters[1000:].tolist(), x[1000:])
    assert with_nuisance == calibrator.score(parameters[1000:, :1], x[1000:])
    with pytest.raises(ValueError, match=r"theta must have shape \(n, 1\)"):
        calibrator.score(np.ones((3, 3)), x[:3])
    with pytest.raises(ValueError, match="same number of rows"):
        calibrator.score(parameters[:3], x[:2])


def _randomized():
    model = fab.examples.GaussianMean()
    return model, fab.Waldo(model.posterior, n_samples=20)


def _discrete():
    model = fab.examples.Counting()
    return model, model.statistic()


@pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")
@pytest.mark.filterwarnings("error::fabulous.DataReuseWarning")
@pytest.mark.parametrize("example", [_randomized, _discrete])
def test_scoring_calibration_pairs_warns_unless_the_design_repeats_its_parameters(example):
    # a cross-validation of a design that repeats its θ holds out pairs that share θ
    model, statistic = example()
    calibrator = fab.Calibrator(statistic, method="marginal_conformal", levels=0.5)
    theta = model.prior.sample(300, rng=0)
    x = model.simulate(theta, rng=1)
    calibrator.fit(theta[:200], x[:200])
    with pytest.warns(fab.DataReuseWarning, match="50 of 150 .* among the calibration"):
        calibrator.score(theta[150:], x[150:])
    theta = np.tile(theta[:100], (3, 1))
    x = model.simulate(theta, rng=1)
    assert calibrator.fit(theta[:200], x[:200]).score(theta[200:], x[200:]) < 0


def _scored(calibration, held_out):
    calibrator = fab.Calibrator(fab.Statistic(lambda theta, x: x), method="marginal_conformal")
    calibrator.fit(calibration, np.arange(len(calibration)))
    calibrator.score(held_out, np.arange(len(held_out)))


def test_the_score_finds_reused_parameters_in_float32_though_some_repeat_by_chance():
    theta = np.random.default_rng(0).random((20_000, 1), np.float32)
    assert len(np.unique(theta)) < len(theta)
    with pytest.warns(fab.DataReuseWarning, match="2000 of 2000 .* among the calibration"):
        _scored(theta, theta[:2_000])


@pytest.mark.filterwarnings("error::fabulous.DataReuseWarning")
@pytest.mark.parametrize("folds", [KFold(3), KFold(5), KFold(3, shuffle=True, random_state=0)])
@pytest.mark.parametrize("design", [np.repeat, np.tile])
@pytest.mark.parametrize("pairs", [2, 3])
def test_folds_of_a_design_that_repeats_its_parameters_are_not_reuse(folds, design, pairs):
    theta = design(np.random.default_rng(0).normal(size=200), pairs)
    for calibration, held_out in folds.split(theta):
        _scored(theta[calibration], theta[held_out])


@pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")
@pytest.mark.parametrize("seeded_by", [int, np.random.default_rng])
def test_the_score_of_a_randomized_statistic_is_reproducible(seeded_by):
    random_state = seeded_by(0)
    model, statistic = _randomized()
    theta = model.prior.sample(300, rng=0)
    x = model.simulate(theta, rng=1)
    calibrator = fab.Calibrator(
        statistic, method="marginal_conformal", levels=0.5, random_state=random_state
    )
    calibrator.fit(theta[:200], x[:200])
    score = calibrator.score(theta[200:], x[200:])
    assert score == calibrator.score(theta[200:], x[200:])
    # draws from the seed itself would repeat those of data simulated with it
    assert score != calibrator.score(theta[200:], x[200:], rng=0)
    if isinstance(random_state, np.random.Generator):
        assert random_state.random() == np.random.default_rng(0).random()


@pytest.mark.filterwarnings("ignore::fabulous.DataReuseWarning")
def test_learning_curve_uses_the_score():
    calibrator = fab.Calibrator(STATISTIC, method="partition", levels=0.9, random_state=0)
    _, _, scores = learning_curve(
        calibrator, THETA, X, train_sizes=[300, 2000], cv=2, error_score="raise"
    )
    assert scores[0].mean() < scores[1].mean()


@pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")
@pytest.mark.parametrize("name", ["heteroscedastic", "scale", "step"])
def test_the_score_orders_learners_by_their_exact_local_coverage_error(name):
    level = np.array([0.9])
    model, statistic_name, _ = exact_coverage.example(name)
    statistic = model.statistic(statistic_name)
    theta, x, _ = exact_coverage.simulate(model, 4000, 0)
    held_out, held_out_x, _ = exact_coverage.simulate(model, 4000, 1)
    measured = []
    for learner in [
        boosting_quantile(),
        boosting_quantile(max_iter=10),
        boosting_quantile(max_iter=3),
        QuantileRegressor(alpha=0.0),
    ]:
        calibrator = fab.Calibrator(statistic, levels=0.9, estimator=learner, random_state=0)
        coverage, weights = exact_coverage.evaluate(name, calibrator.fit(theta, x), level)
        error = weights @ np.abs(coverage[:, 0] - 0.9)
        measured.append((error, calibrator.score(held_out, held_out_x)))
    compared = [
        (better, worse)
        for (error, better), (other, worse) in itertools.combinations(sorted(measured), 2)
        if other > 1.2 * error
    ]
    assert len(compared) >= 4
    assert all(better > worse for better, worse in compared)
