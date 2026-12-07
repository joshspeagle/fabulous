import warnings

import numpy as np

import fabulous as fab


def test_sets_from_pvalues_reproduce_lf2i_which_differs_only_at_ties(recorded, data):
    # lf2i accepts p >= α and fabulous p > α (spec §1); the recorded p have no ties at α
    assert not (data["p"] == 0.1).any()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.GridWarning)  # uniform p reach the boundary
        sets = fab.PValues(data["p"], data["grid_1d"]).sets(0.9)
    np.testing.assert_array_equal(sets.mask[:, 0], recorded["neyman_pvalues"])


def test_split_conformal_sets_reproduce_lf2i(recorded, data):
    # the legacy fixture: a conditional mean and a log variance, both linear in x, whose
    # squared normalized residual is the Waldo statistic of those moments; both sides
    # take the ⌈(n + 1)(1 − α)⌉-th smallest of the 200 calibration statistics
    statistic = fab.Waldo.from_moments(
        lambda x: 0.8 * np.asarray(x)[:, 0] + 0.1,
        lambda x: np.exp(0.3 * np.asarray(x)[:, 0] - 0.5),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)  # 200 pairs, as recorded
        # sets truncated at the boundary, and the points' [min, max], as lf2i reports them
        warnings.simplefilter("ignore", fab.GridWarning)
        calibrator = fab.Calibrator(
            statistic, method="marginal_conformal", levels=0.9, random_state=0
        )
        calibrator = calibrator.fit(data["calib_theta"], data["calib_x"])
        sets = calibrator.confidence_sets(data["grid_1d"], data["conformal_x"], 0.9)
        bounds = sets.intervals()[:, 0, 0]
    np.testing.assert_array_equal(bounds, recorded["split_conformal_bounds"])
