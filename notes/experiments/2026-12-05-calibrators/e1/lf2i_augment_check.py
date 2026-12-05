"""Does lf2i's conditional cutoff resampling actually condition on theta?

Question
    lf2i.calibration.p_values.augment_calibration_set(conditional_resampling=True) should draw
    each cutoff tau_i from T | theta near theta_i. conditional_sampling() concatenates draws in
    the order of the theta bins, while the rows they are paired with stay in the original order.
Design
    M2, n = 10,000, data seed default_rng(0), np.random.seed(0) for lf2i. Spearman correlation of
    |theta| with tau (the data's own |theta|-T correlation is the target) for lf2i conditional,
    lf2i marginal and the k-nearest-neighbor resampling used by e1 (knn_augment).
Result
    lf2i conditional: -0.004, the same as marginal (-0.002); data and knn_augment: 0.39. The
    conditional option is in effect marginal resampling (see lf2i_augment_check.out).
"""
import numpy as np
from scipy.stats import spearmanr

import calib_bench as cb
from lf2i.calibration.p_values import augment_calibration_set

m = cb.MODELS["M2"]()
th, T = m.sample(10000, np.random.default_rng(0))
print("spearman(|theta_i|, T_i) data           ", round(spearmanr(np.abs(th[:, 0]), T)[0], 3))
np.random.seed(0)
X, y = augment_calibration_set(T, th, 5, True, 50)
print("lf2i conditional: spearman(|theta|, tau)", round(spearmanr(np.abs(X[:, 1]), X[:, 0])[0], 3))
np.random.seed(0)
X, y = augment_calibration_set(T, th, 5, False, 50)
print("lf2i marginal:    spearman(|theta|, tau)", round(spearmanr(np.abs(X[:, 1]), X[:, 0])[0], 3))
X, y = cb.knn_augment(th, T, np.random.default_rng(0))
print("knn (e1):         spearman(|theta|, tau)", round(spearmanr(np.abs(X[:, 1]), X[:, 0])[0], 3))
