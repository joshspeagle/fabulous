"""Results as data frames, labeled arrays and the tables of a notebook."""

import sys
import warnings

import numpy as np
import pytest

import fabulous as fab

# axes of different lengths, so that an exchange of them shows
MESH = fab.Grid.regular([[0, 30], [0, 1]], [31, 5], names=["mass", "age"])
IRREGULAR = fab.Grid([[2.0], [0.5], [3.0]])
VALUES = np.random.default_rng(0).uniform(size=(4, 155))
LEVELS = [0.5, 0.9]
REPORT = fab.CoverageReport(
    [[0.0, 5.0], [1.0, 6.0]], [0.9, 0.7], [0.8, 0.6], [1.0, 0.8], 0.9, names=["mass", "age"]
)


def _sets(values=VALUES, grid=MESH):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.GridWarning)
        return fab.PValues(values, grid).sets(LEVELS)


def test_the_frame_of_sets_has_one_row_for_each_grid_point_in_each_set():
    pytest.importorskip("pandas")
    sets = _sets()
    frame = sets.to_frame()
    assert list(frame.columns) == ["observation", "level", "mass", "age"]
    assert len(frame) == sets.mask.sum()
    for (i, level), rows in frame.groupby(["observation", "level"]):
        np.testing.assert_array_equal(rows[["mass", "age"]], sets.points(i, level))


def test_the_frame_of_pvalues_has_one_row_for_each_observation_and_grid_point():
    pytest.importorskip("pandas")
    pvalues = fab.PValues(VALUES, MESH)
    frame = pvalues.to_frame()
    assert list(frame.columns) == ["observation", "mass", "age", "pvalue"]
    for i, rows in frame.groupby("observation"):
        np.testing.assert_array_equal(rows[["mass", "age"]], MESH.points)
        np.testing.assert_array_equal(rows["pvalue"], VALUES[i])
    frame.loc[0, ["mass", "pvalue"]] = -1.0
    assert MESH.points[0, 0] == 0 and pvalues.values[0, 0] == VALUES[0, 0]


def test_the_frame_of_a_report_has_one_row_for_each_theta():
    pytest.importorskip("pandas")
    frame = REPORT.to_frame()
    assert list(frame.columns) == ["mass", "age", "level", "estimate", "lower", "upper"]
    np.testing.assert_array_equal(frame, [[0, 5, 0.9, 0.9, 0.8, 1], [1, 6, 0.9, 0.7, 0.6, 0.8]])
    frame.loc[0, "estimate"] = 0.0
    assert REPORT.estimate[0] == 0.9
    # a report over the third and the first column of a parameter without names, and no band
    frame = fab.PowerReport([[0.0, 1.0]], [2.0], None, None, 0.9, axes=[2, 0]).to_frame()
    assert list(frame.columns) == ["θ3", "θ1", "level", "estimate", "lower", "upper"]
    assert frame["lower"].isna().all()


def test_the_arrays_of_a_regular_grid_have_a_dimension_for_each_parameter():
    pytest.importorskip("xarray")
    sets = _sets()
    masks, pvalues = sets.to_xarray(), sets.pvalues.to_xarray()
    assert masks.dims == ("observation", "level", "mass", "age")
    assert pvalues.dims == ("observation", "mass", "age")
    for j in (0, 7, 154):
        mass, age = MESH.points[j]
        selected = masks.sel(observation=2, level=0.9, mass=mass, age=age)
        assert selected.item() == sets.mask[2, 1, j]
        assert pvalues.sel(observation=2, mass=mass, age=age).item() == VALUES[2, j]


def test_the_arrays_of_any_other_grid_have_the_parameters_as_coordinates_of_its_points():
    pytest.importorskip("xarray")
    masks = _sets([[0.6, 0.05, 0.2]], IRREGULAR).to_xarray()
    assert masks.dims == ("observation", "level", "point")
    np.testing.assert_array_equal(masks["θ"], [2.0, 0.5, 3.0])
    np.testing.assert_array_equal(masks[0], [[True, False, False], [True, False, True]])


def test_a_parameter_name_that_another_column_has_is_refused():
    clash = fab.Grid(IRREGULAR.points, names=["level"])
    sets = _sets([[0.6, 0.05, 0.2]], clash)
    for table in (sets.to_frame, sets.to_xarray):
        with pytest.raises(ValueError, match=r"parameter names \['level'\]"):
            table()
    assert "<th>level</th>" in sets._repr_html_()  # a table to read has no such limit


@pytest.mark.parametrize(
    ("package", "table"),
    [
        ("pandas", _sets().to_frame),
        ("pandas", _sets().pvalues.to_frame),
        ("pandas", REPORT.to_frame),
        ("xarray", _sets().to_xarray),
        ("xarray", _sets().pvalues.to_xarray),
    ],
)
def test_a_missing_package_is_named_with_the_command_that_installs_it(package, table, monkeypatch):
    monkeypatch.setitem(sys.modules, package, None)
    with pytest.raises(ImportError, match=f"needs {package}; install it .* '{package}'"):
        table()


@pytest.mark.filterwarnings("error::fabulous.GridWarning")
def test_the_table_of_a_notebook_shows_each_set_and_escapes_the_names():
    grid = fab.Grid(IRREGULAR.points, names=["<script>"])
    page = _sets([[0.6, 0.05, 0.4]], grid)._repr_html_()
    assert "<th>&lt;script&gt;</th>" in page and "<script>" not in page
    assert "<td>0</td><td>0.5</td><td>0.333333</td><td>[2, 2]</td>" in page
    assert "<td>0</td><td>0.9</td><td>0.666667</td><td>[2, 3]</td>" in page
    empty = _sets([[0.0, 0.0, 0.0]], grid)._repr_html_()
    assert "<td>empty</td>" in empty
    none = _sets([[0.0, 0.0, 0.0]], grid)[:0]
    assert "<td>" not in none._repr_html_() + none.pvalues._repr_html_()


def test_the_table_of_a_notebook_has_at_most_ten_rows_and_says_how_many_there_are():
    k = 501
    curve = np.full(k, 0.9)
    report = fab.CoverageReport(np.linspace(0, 1, k), curve, curve, curve, 0.9)
    levels = np.linspace(0.1, 0.9, 12)
    expected = fab.ExpectedCoverageReport(levels, levels, levels, levels, 100)
    many = np.tile(VALUES, (5, 1))
    for result, rows in (
        (report, k),
        (expected, 12),
        (fab.PValues(many, MESH), 20),
        (_sets(many), 40),
    ):
        page = result._repr_html_()
        assert page.count("<tr>") == 1 + 10
        assert f"first 10 of {rows} rows" in page
    assert "of" not in REPORT._repr_html_().split("</caption>")[1]


def test_the_table_of_pvalues_gives_the_largest_and_its_parameters():
    page = fab.PValues(VALUES, MESH)._repr_html_()
    j = VALUES[1].argmax()
    cells = (1, VALUES[1, j], *MESH.points[j])
    assert "".join(f"<td>{value:.6g}</td>" for value in cells) in page
