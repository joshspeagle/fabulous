"""What the tests of the calibration package share: calibration pairs whose statistic has
a known law, and small learners."""

import warnings

import numpy as np
from scipy import special
from sklearn.base import BaseEstimator, ClassifierMixin

import fabulous as fab
from fabulous.calibration.backends import NeuralQuantile

MODEL = fab.examples.Heteroscedastic(1)


def _squared_distance(theta, x):
    return ((x - theta) ** 2)[:, 0]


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


class _Level(BaseEstimator):
    # a test learner whose level a calibrator sets through its parameter quantile
    def __init__(self, quantile=0.5):
        self.quantile = quantile


class _Increasing(ClassifierMixin, BaseEstimator):
    # a survival function that increases with the cutoff, the first feature
    def fit(self, features, labels):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features):
        survival = special.expit(features[:, 0])
        return np.column_stack([1 - survival, survival])
