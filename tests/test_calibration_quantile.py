import warnings

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import QuantileRegressor

import fabulous as fab
from fabulous.calibration._quantile import NormalScores, Quantile
from tests.calibration_cases import STATISTIC, THETA, X, _Level, _uniform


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


def test_a_normal_score_fitted_a_few_ulps_below_an_atom_is_mapped_back_to_the_atom(monkeypatch):
    # the linear program returns the atom's score up to its rounding; without the margin
    # half of these cutoffs fall just below the atom
    monkeypatch.setattr(Quantile, "target", NormalScores)
    rng = np.random.default_rng(8)
    theta, t = rng.random((1000, 1)), 0.1 * rng.poisson(1.5, 1000)
    levels = [0.68, 0.9]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator = fab.Calibrator(levels=levels, estimator=QuantileRegressor(alpha=0.0))
        values = calibrator.fit_statistics(theta, t).critical_values(_uniform(50), levels)
    below = np.unique(t)[:, None, None] - values
    assert not ((below > 0) & (below < 1e-6)).any()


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


def test_normal_scores_are_the_same_targets_under_any_increasing_map(monkeypatch):
    # ties share a score, and the infinite statistics' stand-in is one above the largest
    monkeypatch.setattr(Quantile, "target", NormalScores)
    t = np.r_[np.round(np.random.default_rng(0).gamma(2.0, size=100), 1), np.full(10, np.inf)]
    targets = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        for values in (t, np.exp(t), 1e8 + 1e-3 * t):
            calibrator = fab.Calibrator(levels=0.9, estimator=_Recording())
            calibrator.fit_statistics(_uniform(110), values)
            targets.append(calibrator._method.models[0].target)
    for other in targets[1:]:
        np.testing.assert_array_equal(other, targets[0])
    assert targets[0][-1] == targets[0][:100].max() + 1


@pytest.mark.parametrize(
    "t",
    [
        np.full(9, 3.0),
        np.zeros(9),
        np.random.default_rng(0).poisson(1.0, 200).astype(float),
        1e12 + np.random.default_rng(0).standard_normal(300),
    ],
    ids=["constant", "zero", "atoms", "offset"],
)
def test_normal_scores_map_back_at_or_just_above_values_and_increase_beyond_the_largest(t):
    # a cutoff fitted at an atom accepts it (#103), and its score is that of the atom within
    # 8 units of roundoff, the margin, and the rounding of the two maps, as many again; past
    # the largest statistic a higher score still gives a higher cutoff, and none falls below
    # the smallest
    scores = NormalScores(t)
    values = np.unique(t)
    fitted = scores.forward(values)
    mapped = scores.inverse(fitted)
    assert (mapped >= values).all()
    assert (scores.forward(mapped) - fitted <= 8 * np.finfo(float).eps * (1 + abs(fitted))).all()
    assert scores.inverse(scores.scores[:1] - 1) == values[0]
    beyond = scores.inverse(scores.scores[-1] + np.array([0.0, 0.5, 1.0]))
    assert (np.diff(beyond) > 0).all()
    np.testing.assert_allclose(scores.forward(beyond) - scores.scores[-1], [0, 0.5, 1], atol=1e-3)
