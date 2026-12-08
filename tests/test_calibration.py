import pickle
import warnings

import numpy as np
import pytest
import torch
from scipy import special
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    VotingRegressor,
)
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import (
    check_get_params_invariance,
    check_no_attributes_set_in_init,
    check_parameters_default_constructible,
    check_set_params,
)

import fabulous as fab
from fabulous.calibration import _methods
from fabulous.calibration.backends import NeuralQuantile

MODEL = fab.examples.Heteroscedastic(1)


def _squared_distance(theta, x):
    return ((x - theta) ** 2)[:, 0]


def _unevaluated(theta, x):
    raise RuntimeError("the statistic was evaluated")


STATISTIC = fab.Statistic(_squared_distance)
THETA = MODEL.prior.sample(4000, rng=0)
X = MODEL.simulate(THETA, rng=1)
# θ well inside the calibration set, where no extrapolation warning fires
INSIDE = np.array([[-3.0], [0.0], [2.5]])
# the default network in a twentieth of its steps: the calibrator's mechanics, not the
# learner's accuracy, are under test where it is used
QUICK = NeuralQuantile(epochs=5)


def _fit(method, levels=(0.68, 0.9), **options):
    if method in ("quantile", "quantile_conformal"):
        options.setdefault("estimator", QUICK)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)  # the budget warning
        calibrator = fab.Calibrator(
            STATISTIC, method=method, levels=levels, **options, random_state=2
        )
        return calibrator.fit(THETA, X)


def _uniform(n):
    return np.linspace(0, 1, n)[:, None]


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


@pytest.mark.parametrize(
    "method", ["quantile", "pvalue", "quantile_conformal", "marginal_conformal", "partition"]
)
def test_critical_values_increase_with_the_level_and_have_one_column_per_level(method):
    calibrator = _fit(method)
    values = calibrator.critical_values(INSIDE, [0.68, 0.9])
    assert values.shape == (3, 2)
    assert (values[:, 0] <= values[:, 1]).all()
    np.testing.assert_array_equal(calibrator.critical_values(INSIDE, 0.9), values[:, 1])


def test_auto_is_quantile_with_levels_and_pvalue_without():
    assert (
        fab.Calibrator(STATISTIC, levels=0.9, estimator=QUICK).fit(THETA, X).method_ == "quantile"
    )
    assert fab.Calibrator(STATISTIC).fit(THETA, X).method_ == "pvalue"


def test_quantile_rearrangement_removes_crossing_and_warns_with_the_fraction():
    class Reversed(_Level):
        # predicts a cutoff that decreases with the level at θ > 0: crossed at half the θ
        def fit(self, theta, t):
            return self

        def predict(self, theta):
            return np.where(theta[:, 0] > 0, 1 - self.quantile, self.quantile)

    calibrator = fab.Calibrator(method="quantile", levels=[0.5, 0.9], estimator=Reversed())
    with pytest.warns(
        fab.CalibrationWarning,
        match=r"leaves 0\.0% of the calibration statistics above its fit at level 0\.5",
    ):
        calibrator.fit_statistics(_uniform(400) * 2 - 1, np.zeros(400))
    with pytest.warns(fab.CalibrationWarning, match="crossed at 50.0%"):
        values = calibrator.critical_values([[-0.5], [0.5]], [0.5, 0.9])
    np.testing.assert_allclose(values, [[0.5, 0.9], [0.1, 0.5]])


def _check_warnings(calibrator, theta, t):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calibrator.fit_statistics(theta, t)
    return [str(w.message) for w in caught if "the estimator" in str(w.message)]


class _Level(BaseEstimator):
    # a test learner whose level a calibrator sets through its parameter quantile
    def __init__(self, quantile=0.5):
        self.quantile = quantile


class _Mean(_Level):
    # a learner that takes a level and fits the mean whatever it is
    def fit(self, theta, t):
        self.mean = t.mean()
        return self

    def predict(self, theta):
        return np.full(len(theta), self.mean)


@pytest.mark.parametrize(
    ("estimator", "warns"), [(_Mean(), True), (DummyRegressor(strategy="quantile"), False)]
)
def test_a_level_learner_of_the_mean_warns_and_a_quantile_learner_does_not(estimator, warns):
    # the mean leaves about a third of these statistics above it; the quantile leaves α
    calibrator = fab.Calibrator(levels=0.9, estimator=estimator)
    found = _check_warnings(calibrator, THETA, STATISTIC.paired(THETA, X))
    assert bool(found) == warns


class _Leaves(_Level):
    # leaves `above` of distinct statistics strictly above its fit, and predicts, as a
    # column, half a unit below the largest where θ > 0: below the stand-in of an infinite
    # statistic, which is one unit above every finite one, and above all of those;
    # midpoints, as the calibrator fits standardized statistics; whatever its level
    def __init__(self, above=0, quantile=0.5):
        super().__init__(quantile)
        self.above = above

    def fit(self, theta, t):
        ordered = np.sort(t)
        self.cut = ordered[[-self.above - 1, -self.above]].mean()
        self.top = ordered[-1] - 0.5
        return self

    def predict(self, theta):
        return np.where(theta > 0, self.top, self.cut)


class _NaN(_Level):
    def fit(self, theta, t):
        return self

    def predict(self, theta):
        return np.full(len(theta), np.nan)


@pytest.mark.parametrize(("above", "warns"), [(5, True), (15, False), (230, False), (250, True)])
def test_the_quantile_check_warns_exactly_outside_its_band(above, warns):
    # level 0.99, n = 10,000: the odds band [α/2, 2α] in odds is [0.0050, 0.0198] in
    # probability, widened by 4 √(α(1 − α)/n) = 0.0040 to [0.00105, 0.0238]
    calibrator = fab.Calibrator(levels=0.99, estimator=_Leaves(above))
    found = _check_warnings(calibrator, -_uniform(10_000), np.arange(10_000.0))
    assert bool(found) == warns


@pytest.mark.parametrize(("sign", "warns"), [(1, False), (-1, True)])
def test_infinite_statistics_are_ties_only_where_the_fit_reaches_them(sign, warns):
    # 1,000 infinite statistics at θ > 0 and 90 finite ones above the fit elsewhere: where
    # the learner fits the infinite statistics' clipped value they are ties and the share
    # is 0.9% to 10.9%, which holds α = 1%; where it fits below them, it is 10.9%
    theta = np.vstack([-_uniform(9_000), sign * (_uniform(1_000) + 1)])
    t = np.concatenate([np.arange(9_000.0), np.full(1_000, np.inf)])
    calibrator = fab.Calibrator(levels=0.99, estimator=_Leaves(1_090))
    assert bool(_check_warnings(calibrator, theta, t)) == warns


class _Column(_Level):
    # fits each statistic plus 0.5, or minus 0.5 for the top 1%, as a column
    def fit(self, theta, t):
        self.values = np.where(t >= np.quantile(t, 0.99), t - 0.5, t + 0.5)[:, None]
        return self

    def predict(self, theta):
        return self.values


def test_a_learner_that_predicts_a_column_is_checked_row_by_row():
    # 1% above, as level 0.99 asks; compared across rows, about half would be
    calibrator = fab.Calibrator(levels=0.99, estimator=_Column())
    assert _check_warnings(calibrator, _uniform(10_000), np.arange(10_000.0)) == []


class _Zero(_Level):
    def fit(self, theta, t):
        return self

    def predict(self, theta):
        return np.zeros(len(theta))


def test_a_level_learner_that_ignores_its_level_warns_unless_its_fit_is_an_atom():
    calibrator = fab.Calibrator(levels=[0.9, 0.95], estimator=_Leaves(700))
    (found,) = _check_warnings(calibrator, -_uniform(10_000), np.arange(10_000.0))
    assert "same values at levels 0.9, 0.95" in found
    # an atom at 0 of mass 0.97 is the quantile at both levels
    calibrator = fab.Calibrator(levels=[0.9, 0.95], estimator=_Zero())
    t = np.concatenate([np.zeros(9_700), np.arange(1.0, 301.0)])
    assert _check_warnings(calibrator, -_uniform(10_000), t) == []


def test_a_level_learner_that_predicts_nan_raises_naming_the_level():
    calibrator = fab.Calibrator(levels=0.9, estimator=_NaN())
    with pytest.raises(ValueError, match=r"level 0\.9 predicts NaN"):
        calibrator.fit_statistics(_uniform(100), np.arange(100.0))


def test_warnings_name_the_line_of_the_users_call():
    calls = [
        lambda: fab.Calibrator(method="marginal_conformal").fit_statistics(_uniform(9), np.ones(9)),
        lambda: fab.Calibrator(STATISTIC, estimator=_Increasing()).fit(THETA, X),
        lambda: (
            fab.Calibrator(method="marginal_conformal")
            .fit_statistics(_uniform(99), np.ones(99))
            .critical_values([[5.0]], 0.5)
        ),
    ]
    for call in calls:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call()
        assert caught
        assert {w.filename for w in caught} == {__file__}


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


class _Crossing(_Level):
    # a quantile learner of a standard normal statistic whose fits decrease steeply with
    # the level at θ > 0.9, where few pairs lie, so that CV+'s shift leaves them crossed
    def fit(self, theta, t):
        return self

    def predict(self, theta):
        return np.where(theta[:, 0] > 0.9, 10 * (1 - self.quantile), special.ndtri(self.quantile))


@pytest.mark.parametrize("estimator", [QUICK, _Crossing()], ids=["network", "crossing"])
def test_quantile_conformal_cutoffs_are_cv_plus_raised_to_be_monotone_in_the_level(estimator):
    # CV+ (Barber et al. 2021, Eq. 11): the ⌈(n + 1)(1 − α)⌉-th smallest of
    # q̂₋ₖ₍ᵢ₎(θ) + sᵢ over the n pairs, computed here by sorting them all, then the
    # running maximum over the levels, which keeps each level at or above its own CV+
    # cutoff; the calibrator's bisection may only err upward, by a few units of roundoff.
    # With n = 2003 the folds take 5 · 400 pairs, as CV+ needs equal folds
    theta, levels = np.linspace(-1, 1, 2003)[:, None], [0.5, 0.68, 0.9]
    t = np.random.default_rng(0).standard_normal(2003)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator = fab.Calibrator(
            method="quantile_conformal", levels=levels, estimator=estimator, random_state=1
        ).fit_statistics(theta, t)
    method = calibrator._method
    fitted = [fit.predict(INSIDE) for fit in method.fits]
    shifted = np.concatenate(
        [f[:, None, :] + s[None] for f, s in zip(fitted, method.scores, strict=True)], axis=1
    )
    assert [len(scores) for scores in method.scores] == [400] * 5
    ranks = np.ceil(np.round((2000 + 1) * np.array(levels), 9)).astype(int)
    exact = np.sort(shifted, axis=1)[:, ranks - 1, np.arange(len(levels))]
    if isinstance(estimator, _Crossing):
        assert (np.diff(exact, axis=1) < 0).any()  # the running maximum is exercised
    expected = np.maximum.accumulate(exact, axis=1)
    values = calibrator.critical_values(INSIDE, levels)
    assert (values >= expected).all()
    # the error bound: twice the margin of 8 units of roundoff of |q̂₋ₖ(θ)| + max |sᵢ|,
    # the inputs' scale, plus the bisection's 2⁻⁶⁰ of the bracket, under one more unit
    scale = max(
        np.abs(f).max() + np.abs(s).max() for f, s in zip(fitted, method.scores, strict=True)
    )
    np.testing.assert_allclose(values, expected, rtol=0, atol=17 * np.finfo(float).eps * scale)


@pytest.mark.parametrize(
    ("estimator", "name"),
    [
        (GradientBoostingRegressor(loss="quantile", n_estimators=20), "alpha"),
        (QuantileRegressor(alpha=0.0), "quantile"),
        (DummyRegressor(strategy="quantile"), "quantile"),
        (
            make_pipeline(StandardScaler(), QuantileRegressor(alpha=0.0)),
            "quantileregressor__quantile",
        ),
    ],
)
def test_each_fold_fits_its_own_clone_with_its_level_set(estimator, name):
    # the given regressor is left unfitted, and each of the five folds' learners is a
    # distinct object at the level, under the parameter its library names it by
    calibrator = fab.Calibrator(
        method="quantile_conformal", levels=0.68, estimator=estimator, random_state=0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator.fit_statistics(THETA[:1000], X[:1000, 0] ** 2)
    models = [fit.models[0] for fit in calibrator._method.fits]
    assert len({id(model) for model in models}) == 5
    assert all(model.get_params()[name] == 0.68 for model in models)
    assert estimator.get_params()[name] != 0.68
    with pytest.raises(NotFittedError):
        estimator.predict(THETA[:1])


def test_the_kth_of_shifted_values_agrees_with_sorting_through_ties_and_infinities():
    rng = np.random.default_rng(0)
    for case in range(200):
        groups = rng.integers(1, 4)
        shifts = [rng.choice([-1.0, 0.0, 3.0], size=4) for _ in range(groups)]
        values = [
            np.sort(rng.choice([-np.inf, 0.0, 0.5, 2.0, np.inf], size=rng.integers(0, 6)))
            for _ in range(groups)
        ]
        everything = np.sort(
            np.concatenate([s[:, None] + v[None] for s, v in zip(shifts, values, strict=True)], 1)
        )
        for k in range(1, everything.shape[1] + 2):
            exact = everything[:, k - 1] if k <= everything.shape[1] else np.full(4, np.inf)
            found = _methods._kth_of_shifted(shifts, values, k)
            finite = np.isfinite(exact)
            np.testing.assert_array_equal(found[~finite], exact[~finite], err_msg=f"{case}")
            assert (found[finite] >= exact[finite]).all()
            # the bound of the test above, at the inputs' largest scale |3| + |2|
            atol = 17 * np.finfo(float).eps * 5
            np.testing.assert_allclose(found[finite], exact[finite], rtol=0, atol=atol)


def test_quantile_conformal_needs_a_pair_per_fold():
    with pytest.raises(ValueError, match="at least 5 calibration pairs, one per fold, got 4"):
        fab.Calibrator(method="quantile_conformal", levels=0.9).fit_statistics(
            _uniform(4), np.arange(4.0)
        )


def test_split_conformal_cutoff_is_the_ceiling_rank_and_infinite_past_n():
    # n = 9 with ties: the ⌈10 · 0.5⌉ = 5th smallest is 2, the ⌈10 · 0.8⌉ = 8th is 4
    t = np.array([3.0, 1.0, 2.0, 2.0, 2.0, 4.0, 4.0, 0.0, 5.0])
    calibrator = fab.Calibrator(method="marginal_conformal").fit_statistics(_uniform(9), t)
    np.testing.assert_array_equal(calibrator.critical_values([[0.5]], [0.5, 0.8]), [[2.0, 4.0]])
    # α = 0.05 < 1/(n + 1): the 10th smallest of 9 does not exist, every value is accepted
    with pytest.warns(fab.CalibrationWarning, match="infinite at 100.0%"):
        assert np.isposinf(calibrator.critical_values([[0.5]], 0.95)).all()


def test_split_conformal_rank_ignores_the_representation_error_of_the_level():
    # 75 · 0.68 is 51.00000000000001 in float64; the rank is 51, not 52
    calibrator = fab.Calibrator(method="marginal_conformal").fit_statistics(
        _uniform(74), np.arange(74.0)
    )
    cutoffs = calibrator.critical_values([[0.5]], 0.68)
    np.testing.assert_array_equal(cutoffs, [50.0])
    cutoffs += 1  # a writable array, as from every method


def test_split_conformal_pvalues_count_the_ties_as_at_least():
    t = np.array([3.0, 1.0, 2.0, 2.0, 2.0, 4.0, 4.0, 0.0, 5.0])
    method = _methods.Conformal(np.array([0.95]), None).fit(
        _uniform(9), t, np.random.default_rng(0)
    )
    # (1 + #{tᵢ ≥ t}) / 10, with the three ties at 2 counted for t = 2
    values = method.pvalues(np.array([2.0, 2.5, 6.0, -1.0]), _uniform(4))
    np.testing.assert_array_equal(values, [0.8, 0.5, 0.1, 1.0])


def test_pvalue_cutoffs_are_never_the_pairs_own_statistic_nor_infinite():
    rng = np.random.default_rng(3)
    theta = rng.uniform(size=(300, 2))
    t = rng.exponential(size=300)
    t[::7] = np.inf
    cutoffs = _methods.augment(theta, t, rng)
    assert cutoffs.shape == (300, 5)
    assert not (cutoffs == np.arange(300)[:, None]).any()
    assert np.isfinite(t[cutoffs]).all()


def test_pvalue_cutoffs_come_from_neighbors_in_theta():
    # pairs in two far-apart clusters draw their cutoffs only from their own cluster
    theta = (
        np.concatenate([np.zeros((100, 1)), np.ones((100, 1))]) + np.linspace(0, 0.1, 200)[:, None]
    )
    cutoffs = _methods.augment(theta, np.arange(200.0), np.random.default_rng(4))
    assert ((np.arange(200)[:, None] < 100) == (cutoffs < 100)).all()


def test_pvalues_are_zero_for_an_infinite_statistic_and_non_increasing_in_it():
    calibrator = _fit("pvalue", levels=None)
    t = np.array([0.0, 0.5, 1.0, 4.0, np.inf])
    values = calibrator._method.pvalues(t, np.zeros((5, 1)))
    assert values[-1] == 0
    assert (np.diff(values) <= 0).all()


def test_pvalue_critical_values_do_not_change_with_the_blocks_they_are_bisected_in(monkeypatch):
    calibrator = _fit("pvalue", levels=None)
    whole = calibrator.critical_values(INSIDE, [0.68, 0.9])
    monkeypatch.setattr(_methods, "_BISECTED_ROWS", 2)  # one θ per block
    # not bitwise: on some BLAS a row's network output changes by 1 ulp with the rows
    # evaluated beside it (#152), which moves a cutoff by rounding; blocks in the wrong
    # order would give another θ's cutoff, which differs at the first significant digit
    np.testing.assert_allclose(calibrator.critical_values(INSIDE, [0.68, 0.9]), whole, rtol=1e-9)


class _Increasing(ClassifierMixin, BaseEstimator):
    # a survival function that increases with the cutoff, the first feature
    def fit(self, features, labels):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features):
        survival = special.expit(features[:, 0])
        return np.column_stack([1 - survival, survival])


def test_a_pvalue_estimator_that_is_not_monotone_warns_with_the_fraction():
    with pytest.warns(fab.CalibrationWarning, match=r"increases in the cutoff at 100\.0%"):
        fab.Calibrator(STATISTIC, estimator=_Increasing()).fit(THETA, X)


def test_a_non_monotone_pvalue_calibrator_refuses_critical_values_but_gives_pvalues():
    # its sets {t : Ĝ(t ∣ θ) > α} are not intervals in t, so a bisection cutoff would
    # describe a set other than the one confidence_sets returns
    with pytest.warns(fab.CalibrationWarning, match="increases in the cutoff"):
        calibrator = fab.Calibrator(STATISTIC, estimator=_Increasing()).fit(THETA, X)
    with pytest.raises(ValueError, match="no critical value; use pvalues or confidence_sets"):
        calibrator.critical_values(INSIDE, 0.9)
    grid = fab.Grid.regular([-5, 5], 11)
    statistics = STATISTIC.grid(grid, X[:3])
    np.testing.assert_allclose(calibrator.pvalues(grid, X[:3]).values, special.expit(statistics))


_FITS = []


class _Recorded(HistGradientBoostingClassifier):
    def fit(self, X, y, sample_weight=None, *, X_val=None, y_val=None, sample_weight_val=None):
        _FITS.append((X, X_val))
        return super().fit(X, y, X_val=X_val, y_val=y_val)


@pytest.mark.parametrize(("early_stopping", "n"), [(True, 4000), ("auto", 2100)])
def test_pvalue_boosting_early_stops_on_whole_held_out_pairs(early_stopping, n):
    # a pair's five rows share its statistic, so a held-out row whose siblings are in
    # training rewards memorizing pairs (notes/experiments/2026-12-06-pvalue-deficit);
    # 2,100 pairs give 10,500 rows, above "auto"'s 10,000, but only 9,450 in training
    _FITS.clear()
    estimator = _Recorded(max_iter=5, early_stopping=early_stopping, monotonic_cst=[-1, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator = fab.Calibrator(STATISTIC, estimator=estimator, random_state=0)
        calibrator.fit(THETA[:n], X[:n])
    ((train, held),) = _FITS
    assert calibrator._method.model.do_early_stopping_
    # θ, the features after the cutoff, is distinct for each pair
    held_theta, counts = np.unique(held[:, 1], return_counts=True)
    assert len(held_theta) == n // 10 and (counts == 5).all()
    assert len(train) == 5 * (n - n // 10) and not np.isin(train[:, 1], held_theta).any()


def test_pvalue_boosting_without_early_stopping_is_given_no_validation_rows():
    # scikit-learn refuses X_val when early stopping is off
    estimator = HistGradientBoostingClassifier(
        max_iter=5, early_stopping=False, monotonic_cst=[-1, 0]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        fab.Calibrator(STATISTIC, estimator=estimator, random_state=0).fit(THETA[:4000], X[:4000])


class _IncreasingAbove(_Increasing):
    # monotone where θ < 1, increasing in the cutoff where θ ≥ 1
    def predict_proba(self, features):
        survival = special.expit(np.where(features[:, 1] < 1, -1, 1) * features[:, 0])
        return np.column_stack([1 - survival, survival])


def test_a_pvalue_calibrator_refuses_critical_values_only_when_asked_where_its_survival_increases():
    with pytest.warns(fab.CalibrationWarning, match="increases in the cutoff"):
        calibrator = fab.Calibrator(STATISTIC, estimator=_IncreasingAbove()).fit(THETA, X)
    assert np.isfinite(calibrator.critical_values(INSIDE[:2], 0.9)).all()
    with pytest.raises(ValueError, match="increases in the cutoff at one of the values of theta"):
        calibrator.critical_values(INSIDE, 0.9)


def test_partition_conformal_uses_disjoint_halves_and_cells_of_the_minimum_size():
    rng = np.random.default_rng(5)
    method = _methods.Partition(np.array([0.9]), None)
    assert method.min_cell_size == 200  # max(100, ⌈20 / 0.1⌉)
    theta = rng.uniform(size=(4000, 2))
    method.fit(theta, rng.exponential(size=4000) * (1 + theta[:, 0]), rng)
    sizes = [len(values) for values in method.sorted]
    assert len(sizes) > 1
    assert min(sizes) >= method.min_cell_size
    assert sum(sizes) == 2000  # the conformal half alone; the tree saw the other
    assert method.tree.tree_.n_node_samples[0] == 2000


def test_the_budget_warning_fires_exactly_below_its_threshold():
    # conformal has one neighborhood: n · α must reach 20, n = 200 at level 0.9
    for n, warns in ((200, False), (199, True)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fab.Calibrator(method="marginal_conformal", levels=0.9).fit_statistics(
                _uniform(n), np.ones(n)
            )
        budget = [w for w in caught if "would give 20 pairs" in str(w.message)]
        assert bool(budget) == warns
        assert not any("assumed" in str(w.message) for w in budget)
    with pytest.warns(fab.CalibrationWarning, match="level 0.95, assumed as no levels"):
        fab.Calibrator(method="marginal_conformal").fit_statistics(_uniform(399), np.ones(399))
    # quantile in one dimension has 10: n = 2,000 at 0.9
    with pytest.warns(fab.CalibrationWarning, match="about 2000 would give"):
        fab.Calibrator(STATISTIC, levels=0.9, estimator=QUICK).fit(THETA[:1999], X[:1999])


def test_extrapolation_warns_once_per_call_also_in_a_hole_inside_the_bounding_box():
    theta = np.concatenate([np.linspace(-5, -1, 2000), np.linspace(1, 5, 2000)])[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator = fab.Calibrator(method="marginal_conformal").fit_statistics(
            theta, np.ones(4000)
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calibrator.critical_values([[0.0], [0.1], [-3.0]], 0.9)
    assert [str(w.message)[:18] for w in caught] == ["2 of 3 parameter v"]
    # nor at the many points of a dense grid inside the calibration parameters
    with warnings.catch_warnings():
        warnings.simplefilter("error", fab.CalibrationWarning)
        calibrator.critical_values(np.linspace(-4.9, -1.1, 10_000)[:, None], 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", fab.CalibrationWarning)
        calibrator.critical_values([[-3.0], [3.0]], 0.9)


def test_a_discrete_statistic_projects_quantile_cutoffs_onto_its_values():
    model = fab.examples.Counting()
    statistic = fab.Statistic(model.evaluate, discrete=True)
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
    statistic = fab.Statistic(model.evaluate, discrete=True)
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
    with pytest.raises(NotFittedError, match="not fitted"):
        fab.Calibrator(STATISTIC).critical_values(INSIDE, 0.9)
    with pytest.raises(ValueError, match=r"t must have shape \(4000,\)"):
        fab.Calibrator(STATISTIC).fit_statistics(THETA, X)
    with pytest.raises(ValueError, match="NaN at pair 1"):
        fab.Calibrator(method="marginal_conformal").fit_statistics(_uniform(3), [0.0, np.nan, 1.0])
    with pytest.raises(ValueError, match=r"theta must have shape \(n, 1\)"):
        _fit("marginal_conformal").critical_values([[0.0, 1.0]], 0.9)
    with pytest.raises(ValueError, match="at least two distinct parameter values, got 1"):
        fab.Calibrator(method="marginal_conformal").fit_statistics([[0.5], [0.5]], [1.0, 2.0])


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


def test_extrapolation_does_not_warn_at_repeated_calibration_theta_nor_at_corners():
    # 40 pairs at each of 50 θ, as in designs that simulate several observations per θ
    theta = np.repeat(np.linspace(0, 1, 50), 40)[:, None]
    calibrator = fab.Calibrator(method="marginal_conformal").fit_statistics(theta, np.ones(2000))
    with warnings.catch_warnings():
        warnings.simplefilter("error", fab.CalibrationWarning)
        calibrator.critical_values([[0.5], [0.505]], 0.9)
    # the 16 vertices of a 4-cube, where only 1/16 of a ball around θ holds calibration
    # θ: without the doubling each warns with probability exp(−ln 100 · 4.5 / 16) ≈ 0.27
    theta = np.random.default_rng(0).uniform(size=(10_000, 4))
    calibrator = fab.Calibrator(method="marginal_conformal").fit_statistics(theta, np.ones(10_000))
    vertices = np.stack(np.meshgrid(*[[0.0, 1.0]] * 4), axis=-1).reshape(-1, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("error", fab.CalibrationWarning)
        calibrator.critical_values(vertices, 0.9)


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


def test_the_calibrator_follows_scikit_learns_parameter_conventions():
    calibrator = fab.Calibrator(STATISTIC, levels=0.9)
    for check in (
        check_get_params_invariance,
        check_no_attributes_set_in_init,
        check_parameters_default_constructible,
        check_set_params,
    ):
        check("Calibrator", calibrator)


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


def test_a_level_requested_after_fitting_is_checked_against_the_budget():
    # 4,000 pairs suffice for the default 0.95 at fit, not for 0.999 (about 200,000)
    with warnings.catch_warnings():
        warnings.simplefilter("error", fab.CalibrationWarning)
        calibrator = fab.Calibrator(STATISTIC, random_state=2).fit(THETA, X)
    grid = fab.Grid.regular([-5, 5], 201)
    for request in (
        lambda: calibrator.critical_values(INSIDE, 0.999),
        lambda: calibrator.confidence_sets(grid, X[:2], 0.999),
        lambda: calibrator.pvalues(grid, X[:2]).sets(0.999),
    ):
        with pytest.warns(fab.CalibrationWarning, match="few for level 0.999"):
            request()


def test_a_refit_whose_budget_warning_raises_leaves_the_fitted_calibrator_as_it_was():
    calibrator = _fit("quantile")
    before = calibrator.critical_values(INSIDE, [0.68, 0.9])
    with warnings.catch_warnings():
        warnings.simplefilter("error", fab.CalibrationWarning)
        with pytest.raises(fab.CalibrationWarning, match="few"):
            # the default network, which fits 100 pairs in its 100 epochs where the quick
            # one's 10 steps would leave too many above its fit and warn of that first
            calibrator.set_params(estimator=NeuralQuantile()).fit(THETA[:100], X[:100])
    assert calibrator.n_calibration_ == len(THETA)
    np.testing.assert_array_equal(calibrator.critical_values(INSIDE, [0.68, 0.9]), before)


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


def test_a_clone_shares_a_posterior_without_copying_it():
    class Uncopyable:
        # a posterior that cannot be deep-copied, as a model holding a resource
        log_prob = staticmethod(fab.examples.GaussianMean().posterior.log_prob)

        def __deepcopy__(self, memo):
            raise AssertionError("the posterior was copied")

    posterior = Uncopyable()
    assert clone(fab.Calibrator(posterior, levels=0.9)).statistic is posterior


def test_an_unconditional_distribution_is_refused_with_the_calibrators_message():
    calibrator = fab.Calibrator(torch.distributions.Normal(0.0, 1.0))
    with pytest.raises(TypeError, match=r"statistic must be.*got Normal"):
        calibrator.fit(THETA, X)


class _EmpiricalQuantile(_Level):
    # an exact sample quantile, which places its cutoff on an atom of the statistic
    def fit(self, theta, t):
        self.value = np.quantile(t, self.quantile, method="inverted_cdf")
        return self

    def predict(self, theta):
        return np.full(len(theta), self.value)


def test_a_quantile_fitted_at_an_atom_is_not_mapped_back_below_it():
    # regression (#103): m + s·((a − m)/s) rounded below a in 4% to 9% of cases, so a
    # cutoff on an atom rejected the atom and lost its mass from the coverage
    t = np.round(np.random.default_rng(0).gamma(2.0, size=500), 1)
    levels = np.linspace(0.5, 0.99, 50)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator = fab.Calibrator(levels=levels, estimator=_EmpiricalQuantile())
        values = calibrator.fit_statistics(_uniform(500), t).critical_values([[0.5]], levels)
    assert (values[0] >= np.quantile(t, levels, method="inverted_cdf")).all()


def test_statistics_whose_interquartile_range_overflows_them_are_scaled_by_their_range():
    t = (
        np.concatenate([np.zeros(90), np.full(10, 1e10)])
        + np.r_[np.arange(90) * 1e-300, np.zeros(10)]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        # a constant quantile, so that the cutoff tests the scaling, not a learner's fit
        calibrator = fab.Calibrator(
            levels=0.95,
            estimator=DummyRegressor(strategy="quantile"),
        ).fit_statistics(_uniform(100), t)
    assert calibrator.critical_values([[0.5]], 0.95)[0] > 1e9


class _Recording(_Level):
    def fit(self, theta, t):
        self.target = t.copy()
        return self

    def predict(self, theta):
        return np.zeros(len(theta))


@pytest.mark.parametrize("atom", [False, True])
def test_quantile_learners_see_the_same_targets_under_an_affine_map(atom):
    # infinite statistics and, with an atom over the middle half, a zero IQR: the targets,
    # stand-ins and fallback spread are all invariant under t ↦ a + bt (#101)
    t = np.r_[np.arange(100.0) ** 1.5, np.full(10, np.inf)]
    if atom:
        t[5:95] = 7.0
    targets = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        for a, b in [(0.0, 1.0), (0.0, 1e-8), (1e8, 1e4), (-3.0, 1e8)]:
            calibrator = fab.Calibrator(levels=0.9, estimator=_Recording())
            calibrator.fit_statistics(_uniform(110), a + b * t)
            targets.append(calibrator._method.models[0].target)
    for other in targets[1:]:
        np.testing.assert_allclose(other, targets[0], rtol=1e-9, atol=1e-9)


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
    np.testing.assert_array_equal(smoothed, calibrator._accepts(t, theta, level, u)[0])
    np.testing.assert_array_equal(plain, calibrator._accepts(t, theta, level)[0])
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
