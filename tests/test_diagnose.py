"""`diagnose`: the diagnostics of a calibrator from one evaluation of its statistic."""

import pickle
import warnings

import matplotlib
import numpy as np
import pytest

import fabulous as fab

matplotlib.use("Agg")

MODEL = fab.examples.GaussianMean()
GRID = fab.Grid.regular([-12, 12], 481)


def _counted():
    # a statistic, and the numbers of pairs at which it is evaluated
    pairs = []

    def distance(theta, x):
        pairs.append(len(theta))
        return np.abs(x - theta)[:, 0]

    return fab.Statistic(distance), pairs


def _calibrator(method="marginal_conformal", levels=(0.68, 0.9), p=1, n=3_000, **options):
    model = fab.examples.GaussianMean(p)
    theta = np.random.default_rng(0).uniform(-3, 3, size=(n, p))
    statistic = fab.Statistic(lambda theta, x: np.sum((x - theta) ** 2, axis=1))
    options = {"statistic": statistic, "method": method, "levels": levels} | options
    return fab.Calibrator(random_state=2, **options).fit(theta, model.simulate(theta, rng=1))


def _pairs(n=400, p=1):
    theta = np.random.default_rng(3).uniform(-2.9, 2.9, size=(n, p))
    return theta, fab.examples.GaussianMean(p).simulate(theta, rng=4)


def _same(one, other):
    assert type(one) is type(other)
    for name in ("theta", "estimate", "lower", "upper", "level", "names", "axes"):
        np.testing.assert_array_equal(getattr(one, name, None), getattr(other, name, None))


@pytest.mark.parametrize("method", ["marginal_conformal", "quantile"])
def test_a_diagnosis_has_the_numbers_of_the_separate_calls(method):
    posterior = MODEL.posterior
    # a randomized statistic, whose draws the calls share by their seed
    statistic = fab.Waldo(posterior, n_samples=50)
    options = {"estimator": fab.calibration.backends.NeuralQuantile(epochs=2)}
    calibrator = _calibrator(method, statistic=statistic, **options if method == "quantile" else {})
    theta, x = _pairs()
    diagnosis = fab.diagnose(calibrator, theta, x, grid=GRID, n_boot=39, rng=7)
    levels = [0.68, 0.9]
    assert list(diagnosis.coverage) == list(diagnosis.power) == levels
    for level in levels:
        _same(diagnosis.coverage[level], calibrator.coverage(theta, x, level, n_boot=39, rng=7))
        separate = calibrator.coverage(theta, x, level, n_boot=0, rng=7)
        assert diagnosis.coverage[level].pvalue() == separate.pvalue()
        _same(diagnosis.power[level], calibrator.power(GRID, theta, x, level, n_boot=39, rng=7))
    expected = fab.expected_coverage(
        calibrator.contains(theta, x, levels, rng=7), theta, levels=levels
    )
    np.testing.assert_array_equal(diagnosis.expected_coverage.estimate, expected.estimate)
    np.testing.assert_array_equal(
        diagnosis.critical_values, calibrator.critical_values(theta, levels)
    )
    np.testing.assert_array_equal(
        diagnosis.statistics[:, None] <= diagnosis.critical_values,
        calibrator.contains(theta, x, levels, rng=7),
    )


def test_a_diagnosis_evaluates_the_statistic_once_at_the_pairs_and_once_on_the_grid():
    statistic, pairs = _counted()
    calibrator = _calibrator(statistic=statistic)
    theta, x = _pairs(50)
    pairs.clear()
    fab.diagnose(calibrator, theta, x, n_boot=0, rng=0)
    assert sum(pairs) == 50
    pairs.clear()
    fab.diagnose(calibrator, theta, x, grid=GRID, n_boot=0, rng=0)
    assert sum(pairs) == 50 + 50 * len(GRID)


def test_a_diagnosis_over_the_parameters_of_interest_with_a_nuisance():
    model = fab.examples.OnOff()
    parameters = model.prior.sample(4_000, rng=0)
    grid = fab.Grid.regular(model.nuisance_range, 3)
    calibrator = fab.Calibrator(
        model.statistic("fixed_background"), method="partition", levels=0.9, nuisance_grid=grid
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)  # few pairs
        calibrator.fit(parameters[:3_000], model.simulate(parameters[:3_000], rng=1))
        theta, x = parameters[3_000:, :1], model.simulate(parameters[3_000:], rng=2)
        diagnosis = fab.diagnose(calibrator, theta, x, n_boot=0, rng=0)
        _same(diagnosis.coverage[0.9], calibrator.coverage(theta, x, n_boot=0, rng=0))
        assert diagnosis.critical_values.shape == (1_000, 1)


def test_the_pvalue_and_the_first_line_correct_for_the_number_of_levels():
    # one cutoff for all θ, of a statistic that is larger at one end
    theta = np.random.default_rng(0).uniform(0, 1, size=(8_000, 1))
    x = theta + np.where(theta > 0.8, 3, 1) * np.random.default_rng(1).normal(size=(8_000, 1))
    statistic = fab.Statistic(lambda theta, x: np.abs(x - theta)[:, 0])
    calibrator = fab.Calibrator(statistic, method="marginal_conformal", levels=[0.5, 0.9])
    calibrator.fit(theta[:4_000], x[:4_000])
    options = {"n_boot": 0, "rng": 0}
    diagnosis = fab.diagnose(calibrator, theta[4_000:], x[4_000:], **options)
    each = [report.pvalue() for report in diagnosis.coverage.values()]
    assert diagnosis.pvalue() == 2 * min(each) < 1e-4
    lines = diagnosis.summary().splitlines()
    assert lines[0] == "The test finds coverage below nominal at levels 0.5, 0.9 (p < 0.0001)."
    assert repr(diagnosis) == f"Diagnosis({lines[0]})"
    assert "smaller than a cell" in lines[1]
    for line, (level, report) in zip(lines[2:], diagnosis.coverage.items(), strict=True):
        assert line.startswith(f"Level {level}: tests {len(report._counts[0])} cells; average ")
    # 20 pairs leave one cell
    with pytest.warns(fab.DiagnosticWarning, match="20 pairs are too few"):
        few = fab.diagnose(calibrator, theta[-20:], x[-20:], 0.9, **options)
    assert few.summary().startswith("The test does not find coverage below nominal (p = ")
    assert "since the 20 pairs form one cell." in few.summary()
    assert "Level 0.9: tests average coverage only (one cell); average" in few.summary()
    assert pickle.loads(pickle.dumps(few)).summary() == few.summary()


def _dip():
    # three parameters, whose noise doubles where the last is above 0.9, and one cutoff
    def simulate(n, seed):
        rng = np.random.default_rng(seed)
        theta = rng.uniform(size=(n, 3))
        return theta, theta + np.where(theta[:, 2:] > 0.9, 2, 1) * rng.normal(size=(n, 3))

    statistic = fab.Statistic(lambda theta, x: np.sum((x - theta) ** 2, axis=1))
    calibrator = fab.Calibrator(statistic, method="marginal_conformal", levels=0.9)
    return calibrator.fit(*simulate(4_000, 1)), simulate(4_000, 2)


def test_the_mean_volume_is_that_of_the_pairs_wherever_the_reports_are():
    model = fab.examples.Heteroscedastic()  # whose sets grow with θ
    theta = model.prior.sample(1_500, rng=0)
    x = model.simulate(theta, rng=1)
    calibrator = _calibrator(statistic=model.statistic(), method="partition")
    calibrator.fit(theta[:1_000], x[:1_000])
    theta, x, grid = theta[1_000:], x[1_000:], fab.Grid.regular([-15, 15], 601)
    means = calibrator.confidence_sets(grid, x, [0.68, 0.9]).volume.mean(axis=0)
    expected = [f"{mean:.4g}" for mean in means]
    for where in (None, [[0.0]], [[4.0]]):
        diagnosis = fab.diagnose(
            calibrator, theta, x, grid=grid, report_grid=where, n_boot=0, rng=0
        )
        lines = diagnosis.summary().splitlines()[2:]
        assert [line.rpartition(" ")[2] for line in lines] == expected


def test_the_axes_drawn_do_not_change_what_is_tested():
    calibrator, pairs = _dip()
    whole = fab.diagnose(calibrator, *pairs, n_boot=0, rng=0)
    assert whole.pvalue() < 1e-4
    assert "averaged over" not in whole.summary()
    for axes in ([0, 1], [2, 0, 1]):
        chosen = fab.diagnose(calibrator, *pairs, axes=axes, n_boot=0, rng=0)
        assert chosen.pvalue() == whole.pvalue()
        assert chosen.summary().splitlines()[:2] == whole.summary().splitlines()[:2]
    # the report over two parameters says so, and its own test does not see the dip
    chosen = fab.diagnose(calibrator, *pairs, axes=[0, 1], n_boot=0, rng=0)
    assert chosen.coverage[0.9].pvalue() > 0.05
    assert ", averaged over the other parameters" in chosen.summary().splitlines()[2]


def test_the_first_line_says_that_average_coverage_is_below_nominal():
    calibrator, theta = _calibrator(levels=0.9), np.linspace(-2.9, 2.9, 1_000)[:, None]

    def first(missed):  # the sets of these pairs miss θ
        diagnosis = fab.diagnose(calibrator, theta, theta + 100 * missed, n_boot=0, rng=0)
        return diagnosis.pvalue(), diagnosis.summary().splitlines()[0]

    # 877 of 1,000 covered, evenly over θ: too few for the band, and not for the many cells
    p, line = first(np.isin(np.arange(1_000), np.linspace(0, 999, 123).astype(int))[:, None])
    numbers = "Average coverage is below nominal at level 0.9 (0.877, 95% band 0.855 to 0.897)"
    assert p > 0.05
    assert line == f"{numbers}; p = {p:.2g} for the test in cells of θ."
    p, line = first(np.arange(1_000)[:, None] < 123)
    assert line == f"{numbers}. The test finds coverage below nominal at level 0.9 (p < 0.0001)."


@pytest.mark.parametrize(("n", "pairs"), [(1, "1 pair forms"), (500, "500 pairs form")])
@pytest.mark.filterwarnings("ignore:1 pairs are too few")
def test_pairs_of_one_theta_form_one_cell(n, pairs):
    theta, x = np.ones((n, 1)), MODEL.simulate(np.ones((n, 1)), rng=0)
    summary = fab.diagnose(_calibrator(levels=0.9), theta, x, n_boot=0, rng=0).summary()
    assert f"The test is of average coverage, since the {pairs} one cell." in summary


def test_a_diagnosis_is_not_made_by_its_class():
    with pytest.raises(TypeError, match=r"made by fabulous\.diagnose"):
        fab.Diagnosis()


def test_a_diagnosis_gives_each_warning_once():
    calibrator = _calibrator()
    theta, x = _pairs(25)
    theta[0] = np.random.default_rng(0).uniform(-3, 3, size=(1, 1))  # a calibration θ
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fab.diagnose(calibrator, theta, x, grid=GRID, n_boot=0, rng=0)
    messages = [str(each.message) for each in caught]
    assert len(messages) == len(set(messages))
    assert sum(each.category is fab.DataReuseWarning for each in caught) == 1
    assert sum("25 pairs are too few" in message for message in messages) == 1
    assert {each.filename for each in caught} == {__file__}


def test_a_diagnosis_that_fails_gives_the_warnings_that_came_before():
    grids = []

    def distance(theta, x):
        if grids:
            grids.append(len(theta))
            if len(grids) > 2:  # after the pairs
                raise RuntimeError("on the grid")
        return np.abs(x - theta)[:, 0]

    calibrator = _calibrator(statistic=fab.Statistic(distance))
    theta, x = _pairs()
    theta[0] = np.random.default_rng(0).uniform(-3, 3, size=(1, 1))  # a calibration θ
    grids.append(0)
    with (
        pytest.warns(fab.DataReuseWarning, match="1 of 400"),
        pytest.raises(RuntimeError, match="on the grid"),
    ):
        fab.diagnose(calibrator, theta, x, grid=GRID, n_boot=0, rng=0)


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_the_figure_has_a_panel_for_each_diagnostic(theme):
    import matplotlib.pyplot as plt

    calibrator = _calibrator()
    theta, x = _pairs()
    with matplotlib.rc_context(fab.plot.style(theme)):
        full = fab.diagnose(calibrator, theta, x, grid=GRID, n_boot=0, rng=0)
        axes = full.plot()
        assert [ax.get_ylabel() for ax in axes] == [
            *["coverage", "expected volume"] * 2,
            "expected coverage",
            "statistic",
        ]
        assert [ax.get_title() for ax in axes[:4]] == ["level 0.68"] * 2 + ["level 0.9"] * 2
        assert axes[0].figure.get_suptitle() == full.summary().splitlines()[0]
        # the coverage and the volume of a level share a row, and no legend is on the data
        rows = [ax.get_subplotspec().rowspan.start for ax in axes]
        assert rows == [0, 0, 1, 1, 2, 2]
        axes[0].figure.canvas.draw()
        assert all(ax.get_legend().get_window_extent().y1 < ax.bbox.y0 for ax in axes)
        # the critical values, which do not depend on θ here, in the last panel
        curve = next(line for line in axes[-1].lines if line.get_label() == "critical value")
        np.testing.assert_array_equal(curve.get_ydata(), full.critical_values[:, 0])
        # one level and no grid leave three
        assert len(fab.diagnose(calibrator, theta, x, 0.9, n_boot=0, rng=0).plot()) == 3
    plt.close("all")


def test_a_figure_of_more_than_two_parameters_has_the_panels_that_can_be_drawn():
    import matplotlib.pyplot as plt

    calibrator, pairs = _calibrator(p=3), _pairs(p=3)
    axes = fab.diagnose(calibrator, *pairs, n_boot=0, rng=0).plot()
    assert [ax.get_ylabel() for ax in axes] == ["expected coverage"]
    axes = fab.diagnose(calibrator, *pairs, 0.9, axes=[2, 0], n_boot=0, rng=0).plot()
    assert [ax.get_ylabel() for ax in axes] == ["θ1", "expected coverage"]
    assert axes[0].get_title() == "level 0.9, averaged over the other parameters"
    plt.close("all")


@pytest.mark.filterwarnings("ignore::fabulous.FabulousWarning")
def test_the_volume_over_two_parameters_has_the_color_of_pairs_and_not_that_of_coverage():
    import matplotlib.pyplot as plt

    calibrator, pairs = _calibrator(p=2), _pairs(100, p=2)
    grid = fab.Grid.regular([[-9, 9]] * 2, 37)
    diagnosis = fab.diagnose(calibrator, *pairs, 0.9, grid=grid, n_boot=0, rng=0)
    coverage, volume = (ax.collections[0].get_cmap() for ax in diagnosis.plot()[:2])
    beside = fab.plot.pairs([diagnosis.power[0.9]])[0, 1].collections[0].get_cmap()
    assert volume(1.0) == beside(1.0) != coverage(1.0)
    plt.close("all")


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        ({"calibrator": MODEL.posterior}, TypeError, "fitted Calibrator, got .* indicators"),
        ({"level": 1.2}, ValueError, "level"),
        ({"x": np.zeros((3, 1))}, ValueError, "one row|same number|400"),
        ({"report_grid": [[0.0, 1.0]]}, ValueError, "report_grid must have shape"),
        ({"grid": np.zeros((5, 2))}, ValueError, "grid"),
        ({"n_boot": -1}, ValueError, "n_boot"),
    ],
)
def test_invalid_inputs_raise_before_the_statistic_is_evaluated(change, error, match):
    statistic, pairs = _counted()
    theta, x = _pairs()
    calibrator = _calibrator(statistic=statistic)
    pairs.clear()
    options = {"calibrator": calibrator, "theta": theta, "x": x} | change
    with pytest.raises(error, match=match):
        fab.diagnose(**options)
    assert pairs == []


def test_a_calibrator_without_levels_needs_one():
    calibrator = _calibrator(levels=None)
    theta, x = _pairs()
    with pytest.raises(ValueError, match="level is required"):
        fab.diagnose(calibrator, theta, x)
    assert list(fab.diagnose(calibrator, theta, x, [0.9, 0.5], n_boot=0, rng=0).coverage) == [
        0.5,
        0.9,
    ]
