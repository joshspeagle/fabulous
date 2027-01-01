"""The package's own warnings: what is silenced or given once in one thread leaves the filters of
the process, the other threads and the warnings of a user's statistic alone."""

import threading
import warnings

import numpy as np
import pytest

import fabulous as fab

MODEL = fab.examples.GaussianMean()
THETA = MODEL.prior.sample(1_000, rng=0)
X = MODEL.simulate(THETA, rng=1)
HELD_OUT = MODEL.prior.sample(200, rng=2)


def _diagnose(calibrator):
    fab.diagnose(calibrator, HELD_OUT, MODEL.simulate(HELD_OUT, rng=3), n_boot=0, rng=0)


def _sample_sets(calibrator):
    calibrator.sample_sets([[0.0]], start=HELD_OUT, rng=0)


def _calibrator(distance):
    statistic = fab.Statistic(distance)
    return fab.Calibrator(statistic, method="marginal_conformal", levels=0.9).fit(THETA, X)


@pytest.mark.parametrize("call", [_diagnose, _sample_sets])
def test_calls_that_overlap_in_two_threads_leave_later_warnings_as_they_were(call):
    # the first thread to start ends first, while the second is inside the call
    started, inside, ended = (threading.Event() for _ in range(3))

    def distance(theta, x):
        name = threading.current_thread().name
        if name == "first":
            started.set()
            assert inside.wait(60)
        elif name == "second":
            inside.set()
            assert ended.wait(60)
        return np.abs(x - theta)[:, 0]

    calibrator = _calibrator(distance)
    first, second = (
        threading.Thread(target=call, args=[calibrator], name=name) for name in ("first", "second")
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        before = list(warnings.filters)
        first.start()
        assert started.wait(60)
        second.start()
        first.join()
        ended.set()
        second.join()
        assert warnings.filters == before
        caught.clear()
        warnings.warn("of the user", UserWarning, stacklevel=1)
        calibrator.critical_values([[50.0]])  # far from the calibration θ
    assert [each.category for each in caught] == [UserWarning, fab.CalibrationWarning]


@pytest.mark.parametrize("call", [_diagnose, _sample_sets])
def test_the_warnings_of_a_users_statistic_reach_the_user(call):
    def distance(theta, x):
        warnings.warn("the statistic is slow", fab.CalibrationWarning, stacklevel=1)
        return np.abs(x - theta)[:, 0]

    with pytest.warns(fab.CalibrationWarning, match="slow"):
        calibrator = _calibrator(distance)
    with pytest.warns(fab.CalibrationWarning, match="slow"):
        call(calibrator)
