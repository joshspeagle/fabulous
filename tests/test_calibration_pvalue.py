import warnings

import numpy as np
import pytest
import torch
from scipy import special
from sklearn.ensemble import HistGradientBoostingClassifier

import fabulous as fab
from fabulous import _arrays
from fabulous.calibration import _pvalue
from fabulous.calibration.backends import NeuralMonotone
from tests.calibration_cases import INSIDE, STATISTIC, THETA, X, _fit, _Increasing


def test_pvalue_cutoffs_are_never_the_pairs_own_statistic():
    rng = np.random.default_rng(3)
    theta = rng.uniform(size=(300, 2))
    cutoffs = _pvalue.augment(theta, rng.exponential(size=300), rng)
    assert cutoffs.shape == (300, 5)
    assert not (cutoffs == np.arange(300)[:, None]).any()


def test_pvalue_cutoffs_come_from_neighbors_in_theta():
    # pairs in two far-apart clusters draw their cutoffs only from their own cluster
    theta = (
        np.concatenate([np.zeros((100, 1)), np.ones((100, 1))]) + np.linspace(0, 0.1, 200)[:, None]
    )
    cutoffs = _pvalue.augment(theta, np.arange(200.0), np.random.default_rng(4))
    assert ((np.arange(200)[:, None] < 100) == (cutoffs < 100)).all()


def test_pvalues_are_non_increasing_in_the_statistic_and_constant_above_the_calibrations():
    # and 0 at infinity, which no calibration statistic is
    calibrator = _fit("pvalue", levels=None)
    largest = calibrator._method.range[1]
    t = np.array([0.0, 0.5, 1.0, 4.0, largest, 2 * largest, np.inf])
    values = calibrator._method.pvalues(t, np.zeros((7, 1)))
    assert (np.diff(values) <= 0).all()
    assert values[-1] == 0 < values[-2] == values[-3] < values[0]


def test_pvalue_critical_values_do_not_change_with_the_blocks_they_are_bisected_in(monkeypatch):
    calibrator = _fit("pvalue", levels=None)
    whole = calibrator.critical_values(INSIDE, [0.68, 0.9])
    monkeypatch.setattr(_arrays, "BLOCK_ENTRIES", 2)  # one θ per block
    # not bitwise: on some BLAS a row's network output changes by 1 ulp with the rows
    # evaluated beside it (#152), which moves a cutoff by rounding; blocks in the wrong
    # order would give another θ's cutoff, which differs at the first significant digit
    np.testing.assert_allclose(calibrator.critical_values(INSIDE, [0.68, 0.9]), whole, rtol=1e-9)


def test_a_pvalue_does_not_depend_on_the_number_of_grid_points_beside_it():
    # the calibrator's own arithmetic, in every bit; the network's outputs, which some BLAS
    # round by the other rows of a block (#152), are replaced by products of one row each
    calibrator = _fit("pvalue", levels=None, estimator=NeuralMonotone(epochs=1))
    calibrator._method.model.network_ = lambda rows: rows * torch.linspace(-2, 2, 18).double()
    grid = np.linspace(-4, 4, 41)[:, None]
    whole = calibrator.pvalues(grid, X[:64]).values
    alone = [calibrator.pvalues(point[None], X[:64]).values for point in grid]
    np.testing.assert_array_equal(np.hstack(alone), whole)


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
    # above the calibration statistics Ĝ keeps its value at the largest
    statistics = np.minimum(STATISTIC.grid(grid, X[:3]), calibrator._method.range[1])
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
