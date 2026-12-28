import warnings

import numpy as np
import pytest

import fabulous as fab
from tests.calibration_cases import INSIDE, QUICK, STATISTIC, THETA, X, _Increasing, _uniform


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
