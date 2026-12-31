import warnings

import numpy as np
import pytest
from scipy import special
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import fabulous as fab
from fabulous.calibration import _conformal
from fabulous.calibration._quantile import NormalScores
from tests.calibration_cases import INSIDE, QUICK, THETA, X, _Level, _uniform


class _Crossing(_Level):
    # a quantile learner of a standard normal statistic whose fits decrease steeply with
    # the level at θ > 0.9, where few pairs lie, so that CV+'s shift leaves them crossed
    def fit(self, theta, t):
        return self

    def predict(self, theta):
        return np.where(theta[:, 0] > 0.9, 10 * (1 - self.quantile), special.ndtri(self.quantile))


@pytest.mark.parametrize("estimator", [QUICK, _Crossing()], ids=["network", "crossing"])
def test_quantile_conformal_cutoffs_are_cv_plus_raised_to_be_monotone_in_the_level(estimator):
    # CV+ (Barber et al. 2021, Eq. 11) on normal scores: the ⌈(n + 1)(1 − α)⌉-th smallest of
    # g₋ₖ₍ᵢ₎⁻¹(f₋ₖ₍ᵢ₎(θ) + sᵢ) over the n pairs, computed here by sorting them all, then the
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
    fitted = [fit.predict_target(INSIDE) for fit in method.fits]
    folds = list(zip(method.fits, fitted, method.scores, strict=True))
    mapped = np.concatenate(
        [fit.map.inverse(f[:, None, :] + s[None]) for fit, f, s in folds], axis=1
    )
    assert [len(scores) for scores in method.scores] == [400] * 5
    ranks = np.ceil(np.round((2000 + 1) * np.array(levels), 9)).astype(int)
    exact = np.sort(mapped, axis=1)[:, ranks - 1, np.arange(len(levels))]
    if isinstance(estimator, _Crossing):
        assert (np.diff(exact, axis=1) < 0).any()  # the running maximum is exercised
    expected = np.maximum.accumulate(exact, axis=1)
    values = calibrator.critical_values(INSIDE, levels)
    assert (values >= expected).all()
    # the margin, about 16 units of roundoff of the scores' size, and the bracket's last width
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-13)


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


def test_the_kth_of_mapped_scores_agrees_with_sorting_through_ties_and_infinities():
    # a value of shift + s below every score of its map counts as below every cutoff, and no
    # cutoff is below the smallest value
    rng = np.random.default_rng(0)
    for case in range(60):
        groups = rng.integers(1, 4)
        maps = [NormalScores(rng.poisson(2.0, 30).astype(float)) for _ in range(groups)]
        shifts = rng.choice([-1.0, 0.0, 0.3, 2.0], size=(groups, 4))
        scores = np.sort(
            rng.choice([-1.5, 0.0, 0.5, 2.0, np.inf], size=(groups, rng.integers(1, 6)))
        )
        raw = [shift[:, None] + s[None] for shift, s in zip(shifts, scores, strict=True)]
        values = [g.inverse(z) for g, z in zip(maps, raw, strict=True)]
        lowest = np.concatenate(values, axis=1).min(axis=1)
        counted = [
            np.where(z < g.scores[0], -np.inf, v) for g, z, v in zip(maps, raw, values, strict=True)
        ]
        everything = np.maximum(np.sort(np.concatenate(counted, axis=1)), lowest[:, None])
        for k in range(1, everything.shape[1] + 2):
            exact = everything[:, k - 1] if k <= everything.shape[1] else np.full(4, np.inf)
            found = _conformal._kth_of_mapped(maps, shifts, scores, k)
            finite = np.isfinite(exact)
            assert (found[~finite] == np.inf).all(), case
            assert (found[finite] >= exact[finite]).all()
            np.testing.assert_allclose(found[finite], exact[finite], rtol=1e-12, atol=1e-12)


def test_the_kth_of_mapped_scores_counts_a_score_of_zero_at_a_fold_of_equal_statistics():
    # one fold trained on 1 alone, whose score is 0, and one on {0, 1}, whose fit is at 0:
    # the values are 1 and 0. A margin relative to the sizes 0 of the first fold's fit and
    # score vanishes, and counted its value 1 as below every cutoff
    ones, mixed = NormalScores(np.ones(4)), NormalScores(np.array([0.0, 1.0, 1.0, 1.0]))
    shifts = np.array([[0.0], mixed.scores[:1]])
    found = [_conformal._kth_of_mapped([ones, mixed], shifts, np.zeros((2, 1)), k) for k in (1, 2)]
    assert found[1] >= 1
    np.testing.assert_allclose(np.ravel(found), [0, 1], atol=1e-14)


def test_normal_scores_cutoffs_are_the_largest_statistics_that_cv_plus_accepts():
    # CV+ accepts t at θ while fewer than ⌈(n + 1)(1 − α)⌉ of the pairs have a score
    # sᵢ below g₋ₖ₍ᵢ₎(t) − f₋ₖ₍ᵢ₎(θ), all computed without fold k(i), counted here one pair at
    # a time. The statistic is rounded, so that it has ties, and its scale varies with θ
    rng = np.random.default_rng(0)
    theta, levels = np.linspace(-1, 1, 503)[:, None], [0.5, 0.9]
    at_theta = np.array([[-0.9], [0.0], [0.8]])
    t = np.round(np.exp(3 * theta[:, 0]) * rng.chisquare(1, 503), 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator = fab.Calibrator(
            method="quantile_conformal", levels=levels, estimator=QUICK, random_state=1
        ).fit_statistics(theta, t)
    method = calibrator._method
    values = calibrator.critical_values(at_theta, levels)

    def below(at, j):
        # the pairs whose score is below that of the statistic `at` at at_theta
        return sum(
            (s[None, :, j] < (f.map.forward(at) - f.predict_target(at_theta)[:, j])[:, None]).sum(1)
            for f, s in zip(method.fits, method.scores, strict=True)
        )

    for j, rank in enumerate([251, 451]):  # of the 500 scored pairs
        gap = 1e-9 * np.maximum(values[:, j], 1)
        assert (below(values[:, j] - gap, j) < rank).all()
        assert (below(values[:, j] + gap, j) >= rank).all()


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
    method = _conformal.Conformal(np.array([0.95]), None).fit(
        _uniform(9), t, np.random.default_rng(0)
    )
    # (1 + #{tᵢ ≥ t}) / 10, with the three ties at 2 counted for t = 2
    values = method.pvalues(np.array([2.0, 2.5, 6.0, -1.0]), _uniform(4))
    np.testing.assert_array_equal(values, [0.8, 0.5, 0.1, 1.0])


def test_a_pvalue_equal_to_alpha_is_rejected_where_alpha_is_no_short_decimal():
    calibrator = fab.Calibrator(fab.Statistic(lambda theta, x: x), method="marginal_conformal")
    with pytest.warns(fab.CalibrationWarning):  # the budget
        calibrator.fit([[0.0], [1.0]], np.array([0.0, 1.0]))
        inside = calibrator.contains([[0.5], [0.5]], np.array([1.0, 2.0]), 2 / 3)
    assert inside.tolist() == [True, False]  # p-values 2/3 and 1/3


def test_partition_conformal_uses_disjoint_halves_and_cells_of_the_minimum_size():
    rng = np.random.default_rng(5)
    method = _conformal.Partition(np.array([0.9]), None)
    assert method.min_cell_size == 200  # max(100, ⌈20 / 0.1⌉)
    theta = rng.uniform(size=(4000, 2))
    method.fit(theta, rng.exponential(size=4000) * (1 + theta[:, 0]), rng)
    sizes = [len(upper) for _, upper in method.edges]
    assert len(sizes) > 1
    assert min(sizes) >= method.min_cell_size
    assert sum(sizes) == 2000  # the conformal half alone; the tree saw the other
    assert method.tree.tree_.n_node_samples[0] == 2000
