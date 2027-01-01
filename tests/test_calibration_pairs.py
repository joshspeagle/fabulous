"""The calibrator's coverage, power and p-values at held-out pairs (#108)."""

import functools
import warnings

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

import fabulous as fab
from fabulous.calibration.backends import NeuralMonotone
from tests.calibration_cases import QUICK

pytestmark = [
    pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning"),  # few pairs
    pytest.mark.filterwarnings("ignore::fabulous.GridWarning"),
    pytest.mark.filterwarnings("ignore::fabulous.DiagnosticWarning"),  # few refits
]

GAUSSIAN = fab.examples.GaussianMean()
PLANE = fab.examples.Heteroscedastic(2)
COUNTS = fab.examples.Counting()
ON_OFF = fab.examples.OnOff()
NUISANCE_GRID = fab.Grid.regular(ON_OFF.nuisance_range, 5)
# case: the model, its statistic and the columns of θ that are parameters of interest
CASES = {
    "one parameter": (GAUSSIAN, fab.LogPosterior(GAUSSIAN.posterior), 1),
    "several parameters": (
        PLANE,
        fab.Statistic(lambda theta, x: ((x - theta) ** 2).sum(axis=1)),
        2,
    ),
    "a nuisance": (ON_OFF, ON_OFF.statistic(), 1),
    "a discrete statistic": (COUNTS, COUNTS.statistic(), 1),
    # its posterior draws come from rng
    "a randomized statistic": (GAUSSIAN, fab.Waldo(GAUSSIAN.posterior, n_samples=20), 1),
}
LEARNERS = {"quantile": QUICK, "pvalue": NeuralMonotone(epochs=1)}
REPORT = ("theta", "estimate", "lower", "upper", "level", "axes")


def _pairs(case, n, seed):
    model = CASES[case][0]
    theta = model.prior.sample(n, rng=seed)
    return theta, model.simulate(theta, rng=seed + 1)


@functools.cache
def _fit(case, method, levels=None):
    _, statistic, p = CASES[case]
    theta, x = _pairs(case, 600, 0)
    calibrator = fab.Calibrator(
        statistic,
        method=method,
        levels=levels,
        estimator=LEARNERS.get(method),
        nuisance_grid=NUISANCE_GRID if theta.shape[1] > p else None,
        random_state=2,
    )
    return calibrator.fit(theta, x)


def _held_out(case, n=150):
    theta, x = _pairs(case, n, 10)
    return theta[:, : CASES[case][2]], x


def _assert_same_report(report, expected):
    for name in REPORT:
        np.testing.assert_array_equal(getattr(report, name), getattr(expected, name), name)


@pytest.mark.parametrize("seeded", [int, np.random.default_rng])
@pytest.mark.parametrize("case", list(CASES))
def test_coverage_is_that_of_the_indicators_of_contains(case, seeded):
    theta, x = _held_out(case)
    calibrator = _fit(case, "partition")
    options = {"grid": theta[:5, :1], "n_boot": 3, "bins": 4, "axes": [0]}
    report = calibrator.coverage(theta, x, 0.8, **options, randomize=True, rng=seeded(3))
    rng = seeded(3)
    inside = calibrator.contains(theta, x, 0.8, randomize=True, rng=rng)
    expected = fab.coverage(inside, theta, level=0.8, **options, rng=rng)
    _assert_same_report(report, expected)
    np.testing.assert_array_equal(report.bins.estimate, expected.bins.estimate)


@pytest.mark.parametrize("case", list(CASES))
def test_power_is_that_of_the_confidence_sets(case):
    theta, x = _held_out(case)
    calibrator = _fit(case, "partition")
    grid = fab.Grid(_pairs(case, 40, 20)[0][:, : theta.shape[1]])
    options = {"n_boot": 3, "axes": [0]}
    report = calibrator.power(
        grid, theta, x, 0.8, report_grid=theta[:5, :1], **options, randomize=True, rng=3
    )
    sets = calibrator.confidence_sets(grid, x, 0.8, randomize=True, rng=3)
    _assert_same_report(report, fab.power(sets, theta, grid=theta[:5, :1], **options, rng=3))


def test_the_one_level_of_the_fit_is_the_default_and_several_are_refused():
    theta, x = _held_out("one parameter")
    grid = np.linspace(-6, 6, 61)
    calibrator = _fit("one parameter", "quantile", 0.8)
    _assert_same_report(
        calibrator.coverage(theta, x, n_boot=0, rng=3),
        fab.coverage(calibrator.contains(theta, x), theta, level=0.8, n_boot=0, rng=3),
    )
    assert calibrator.power(grid, theta, x, n_boot=0, rng=3).level == 0.8
    several = _fit("one parameter", "quantile", (0.5, 0.8))
    for call in (several.coverage, functools.partial(several.power, grid)):
        with pytest.raises(ValueError, match=r"level is required .* fitted at \[0\.5, 0\.8\]"):
            call(theta, x)
        with pytest.raises(ValueError, match=r"one number in \(0, 1\), got \[0\.5, 0\.8\]"):
            call(theta, x, [0.5, 0.8])
        with pytest.raises(ValueError, match=r"level 0\.7 was not fitted"):
            call(theta, x, 0.7)


# a randomized statistic draws differently on a grid, and "marginal_conformal" takes no
# nuisance grid
@pytest.mark.parametrize(
    ("case", "method"),
    [
        *((case, method) for case in list(CASES)[:4] for method in ("pvalue", "partition")),
        ("one parameter", "marginal_conformal"),
        ("a discrete statistic", "marginal_conformal"),
    ],
)
def test_pvalues_at_pairs_are_those_on_a_grid_that_holds_their_theta(case, method):
    theta, x = _held_out(case, 40)
    calibrator = _fit(case, method)
    values = calibrator.pvalues_at(theta, x)
    assert values.shape == (40,)
    # the network's output for a row can change by rounding with the rows evaluated beside
    # it (#152)
    on_grid = np.diagonal(calibrator.pvalues(fab.Grid(theta), x).values)
    np.testing.assert_allclose(values, on_grid, rtol=1e-9)
    assert len(np.unique(values)) > 5  # a constant would agree with anything


@pytest.mark.parametrize("case", list(CASES))
def test_pvalues_at_exceed_alpha_exactly_where_contains_accepts(case):
    theta, x = _held_out(case)
    calibrator = _fit(case, "partition")
    values = calibrator.pvalues_at(theta, x, randomize=True, rng=3)
    for level in (0.5, 0.9):
        inside = calibrator.contains(theta, x, level, randomize=True, rng=3)
        np.testing.assert_array_equal(values > round(1 - level, 12), inside)


def test_pvalues_at_refuses_what_pvalues_refuses():
    theta, x = _held_out("one parameter")
    with pytest.raises(TypeError, match=r"pvalues_at gives p-values, and .* critical values"):
        _fit("one parameter", "quantile", 0.8).pvalues_at(theta, x)
    with pytest.raises(TypeError, match='randomize is for method "marginal_conformal"'):
        _fit("one parameter", "pvalue").pvalues_at(theta, x, randomize=True)

    class Broken(NeuralMonotone):
        def predict_proba(self, features):
            return np.full((len(features), 2), np.nan)

    calibrator = fab.Calibrator(CASES["one parameter"][1], estimator=Broken(epochs=1))
    calibrator.fit(*_pairs("one parameter", 600, 0))
    with pytest.raises(ValueError, match=r"p-values in \[0, 1\]"):
        calibrator.pvalues_at(theta, x)


def _calls(calibrator):
    return {
        "coverage": functools.partial(calibrator.coverage, level=0.8, n_boot=0, rng=0),
        "power": functools.partial(
            calibrator.power, np.linspace(-6, 6, 61), level=0.8, n_boot=0, rng=0
        ),
        "pvalues_at": calibrator.pvalues_at,
    }


@pytest.mark.parametrize("name", ["coverage", "power", "pvalues_at"])
def test_reused_calibration_pairs_warn_once_with_their_count(name):
    call = _calls(_fit("one parameter", "partition"))[name]
    theta, x = _held_out("one parameter")
    reused, x_reused = _pairs("one parameter", 600, 0)
    with pytest.warns(fab.DataReuseWarning, match="5 of 155") as record:
        call(np.vstack([theta, reused[:5]]), np.vstack([x, x_reused[:5]]))
    assert sum(issubclass(w.category, fab.DataReuseWarning) for w in record) == 1
    assert record[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error", fab.DataReuseWarning)
        call(theta, x)


def _counted():
    # a fitted calibrator and the list of the evaluations of its statistic since the fit
    calls = []

    def counted(theta, x):
        calls.append(len(theta))
        return ((x - theta) ** 2)[:, 0]

    calibrator = fab.Calibrator(fab.Statistic(counted), method="partition")
    calibrator.fit(*_pairs("one parameter", 600, 0))
    calls.clear()
    return calibrator, calls


@pytest.mark.parametrize("name", ["coverage", "power", "pvalues_at"])
def test_pairs_that_do_not_match_the_fit_are_refused_before_the_statistic_runs(name):
    theta, x = _held_out("one parameter")
    statistic = CASES["one parameter"][1]
    with pytest.raises(NotFittedError, match="not fitted"):
        _calls(fab.Calibrator(statistic))[name](theta, x)
    reused, x_reused = _pairs("one parameter", 600, 0)
    bare = fab.Calibrator(method="partition")
    bare.fit_statistics(reused, statistic.paired(reused, x_reused))
    with pytest.raises(TypeError, match=f"{name} evaluates the statistic"):
        _calls(bare)[name](theta, x)
    calibrator, calls = _counted()
    call = _calls(calibrator)[name]
    with pytest.raises(ValueError, match="theta and x must have the same number of rows"):
        call(theta[:-1], x)
    with pytest.raises(ValueError, match=r"theta must have shape \(n, 1\)"):
        call(np.hstack([theta, theta]), x)
    assert not calls


BAD_OPTIONS = [
    ({"n_boot": -1}, ValueError, "n_boot must be a nonnegative integer"),
    ({"axes": [1]}, ValueError, "axes must hold distinct parameters by index, 0 to 0"),
    ({"randomize": 1}, TypeError, "randomize must be True or False"),
    ({"batch_size": 0}, ValueError, "batch_size must be a positive integer"),
    ({"rng": "seed"}, TypeError, "rng must be"),
]


@pytest.mark.parametrize(
    ("name", "options", "error", "message"),
    [
        *((name, *bad) for name in ("coverage", "power") for bad in BAD_OPTIONS),
        ("coverage", {"bins": 0}, ValueError, "bins must be a positive integer"),
        ("coverage", {"grid": [[0.0, 0.0]]}, ValueError, r"^grid must have shape \(n, 1\)"),
        ("power", {"report_grid": [[0.0, 0.0]]}, ValueError, r"^report_grid must have shape"),
        ("power", {"report_grid": [[np.nan]]}, ValueError, "^report_grid must"),
    ],
)
def test_bad_options_are_refused_before_the_statistic_runs(name, options, error, message):
    calibrator, calls = _counted()
    with pytest.raises(error, match=message):
        _calls(calibrator)[name](*_held_out("one parameter"), **options)
    assert not calls
