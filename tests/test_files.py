"""Results written by `save` and read by `load`."""

import pathlib
import warnings
import zipfile

import numpy as np
import pytest

import fabulous as fab

SAVED = pathlib.Path(__file__).parent / "saved"
GRID_FIELDS = ("points", "names", "weights", "bounds", "support", "shape", "spacing")


def _same(first, second):
    # equal to the last bit, whatever the class of a value
    assert type(first) is type(second)
    if isinstance(first, np.ndarray):
        assert first.dtype == second.dtype
        np.testing.assert_array_equal(first, second)
    elif isinstance(first, tuple):
        assert len(first) == len(second)
        for a, b in zip(first, second, strict=True):
            _same(a, b)
    elif isinstance(first, fab.Grid):
        for name in GRID_FIELDS:
            _same(getattr(first, name), getattr(second, name))
    elif hasattr(first, "save"):
        for name in (vars(first).keys() | vars(second).keys()) - {"_membership"}:
            _same(getattr(first, name), getattr(second, name))
    else:
        assert first == second


def _sampled():
    # two observations at two levels, one set not found
    nan = np.nan
    return fab.SampledSets._unpack(
        {
            "levels": np.array([0.5, 0.9]),
            "members": np.arange(12.0).reshape(6, 2) / 7,
            "counts": np.array([[1, 2], [0, 3]]),
            "intervals": np.array([[[[0, 1], [2, 3]]] * 2, [[[nan] * 2] * 2, [[4, 5], [6, 7]]]]),
            "volume": np.array([[1.5, 2.5], [nan, 3.5]]),
            "volume_error": np.array([[0.01, 0.02], [nan, 0.03]]),
            "calls": np.array([[10, 20], [30, 40]]),
            "names": np.array(["mass", "âge"]),
        }
    )


def _results():
    rng = np.random.default_rng(0)
    mesh = fab.Grid.regular(
        [[0.1, 30.3], [0, 0.7]], [31, 7], names=["mass", "âge"], support=[[0, np.inf], [0, 1]]
    )
    weighted = fab.Grid(rng.normal(size=(217, 1)), weights=rng.uniform(size=217) / 3)
    values = rng.uniform(size=(4, 217))
    theta = rng.uniform(-1, 1, size=(200, 3))
    covered = rng.uniform(size=200) < 0.9
    options = {"level": 0.9, "n_boot": 40, "rng": 1}
    return {
        "sets with p-values": fab.PValues(values, mesh).sets([0.68, 0.95]),
        "sets on a weighted grid": fab.ConfidenceSets(values[:, None] < 0.8, weighted, 0.8),
        "no sets": fab.PValues(values, weighted).sets(0.9)[:0],
        "sampled sets": _sampled(),
        "p-values": fab.PValues(values, weighted),
        "coverage with bins": fab.coverage(covered, theta, axes=[2, 0], bins=3, **options),
        "coverage of all axes": fab.coverage(covered, theta, **options),
        "exact coverage": fab.coverage_exact(
            lambda x: lambda theta: x[:, 0] < 0.9,
            lambda theta, rng: rng.uniform(size=(len(theta), 1)),
            [[0.0], [1.0]],
            level=0.9,
            n_rep=50,
            rng=2,
        ),
        "coverage without a band": fab.CoverageReport([[1.0]], [0.9], None, None, 0.9, names="m"),
        "exact power": fab.power_exact(
            lambda x: fab.PValues(rng.uniform(size=(len(x), 31)), np.arange(31.0)).sets(0.9),
            lambda theta, rng: theta,
            [[0.0], [1.0]],
            n_rep=5,
        ),
        "expected coverage": fab.expected_coverage(covered[:, None], theta, levels=[0.9]),
    }


with warnings.catch_warnings():
    warnings.simplefilter("ignore", fab.FabulousWarning)
    RESULTS = _results()


@pytest.mark.filterwarnings("error::fabulous.FabulousWarning")
@pytest.mark.parametrize("name", RESULTS)
def test_a_loaded_result_equals_the_saved_one_and_does_not_warn_again(name, tmp_path):
    path = tmp_path / "result"  # exactly this name, without NumPy's extension
    RESULTS[name].save(path)
    loaded = fab.load(path)
    _same(loaded, RESULTS[name])
    assert repr(loaded) == repr(RESULTS[name])


def test_sets_save_without_their_calibrator_and_then_refuse_contains(tmp_path):
    model = fab.examples.GaussianMean()
    theta = model.prior.sample(1000, rng=0)
    # a function without a name, which pickle refuses
    statistic = fab.Statistic(lambda theta, x: ((x - theta) ** 2)[:, 0])
    calibrator = fab.Calibrator(statistic, method="marginal_conformal", levels=0.9)
    calibrator.fit(theta, model.simulate(theta, rng=1))
    sets = calibrator.confidence_sets(fab.Grid.regular([-4, 4], 161), [[0.0]], 0.9)
    sets.save(str(tmp_path / "sets.npz"))
    loaded = fab.load(str(tmp_path / "sets.npz"))
    _same(loaded, sets)
    with pytest.raises(TypeError, match=r"no calibrator: .* loaded from a file"):
        loaded.contains([[0.013]])


def test_a_result_of_a_users_subclass_is_loaded_as_its_parent(tmp_path):
    class Limits(fab.PValues):
        pass

    Limits([[0.3, 0.8]], [0.0, 1.0]).save(tmp_path / "limits.npz")
    assert type(fab.load(tmp_path / "limits.npz")) is fab.PValues


def test_a_regular_grid_is_saved_without_its_points(tmp_path):
    grid = fab.Grid.regular([[0, 1], [0, 1]], 300)
    fab.PValues(np.zeros((1, len(grid))), grid).save(tmp_path / "pvalues.npz")
    with np.load(tmp_path / "pvalues.npz") as archive:
        assert [name for name in archive.files if archive[name].size >= len(grid)] == ["values"]


def _altered(tmp_path, name, **entries):
    # the file of a result with other entries, and without those that are None
    RESULTS[name].save(tmp_path / "saved.npz")
    with np.load(tmp_path / "saved.npz") as archive:
        arrays = {**archive, **entries}
    kept = {entry: value for entry, value in arrays.items() if value is not None}
    np.savez(tmp_path / "altered.npz", **kept)
    return tmp_path / "altered.npz"


class Command:
    # an object whose unpickling would run code
    def __reduce__(self):
        return pytest.fail, ("the file ran code",)


def test_a_file_with_a_pickled_object_is_refused_without_reading_the_object(tmp_path):
    path = _altered(tmp_path, "sets with p-values", mask=np.array([Command()], dtype=object))
    with pytest.raises(ValueError, match="cannot be read as a result saved by fabulous"):
        fab.load(path)


@pytest.mark.parametrize(
    ("name", "entries", "message"),
    [
        ("p-values", {"format": 2}, "format 2, and this version of fabulous reads format 1; up"),
        ("p-values", {"format": np.inf}, "cannot convert float infinity"),
        ("coverage of all axes", {"cells_covered": np.array([300])}, "counts of covered pairs"),
        ("p-values", {"class": "Calibrator"}, "'Calibrator'"),
        ("p-values", {"values": np.full((4, 217), 2.0)}, r"p-values in \[0, 1\]"),
        ("p-values", {"weights": np.ones(217)}, "weights do not sum to one"),
        ("sampled sets", {"counts": np.array([[1, 2], [0, 2]])}, "counts are not those of the"),
        ("sampled sets", {"levels": np.array([0.5])}, "do not fit the levels"),
        ("sampled sets", {"volume": np.ones(4)}, "do not fit the levels"),
        # entries that a result can lack
        ("p-values", {"weights": None}, "entries are not those that were saved"),
        ("sets with p-values", {"pvalues": None}, "entries are not those that were saved"),
        ("sets with p-values", {"mask": np.ones((4, 1, 217), bool)}, r"shape \(n, 2, 217\)"),
        ("sets with p-values", {"shape": [10**9, 10**9]}, "does not have 217 points"),
        ("coverage with bins", {"bins_edges_1": np.ones((1, 1))}, "bins.edges must be 2 vectors"),
    ],
)
def test_a_file_of_other_content_is_refused_with_the_reason(name, entries, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        fab.load(_altered(tmp_path, name, **entries))


def test_an_array_with_a_damaged_header_is_refused(tmp_path):
    # NumPy reads the header with Python's tokenizer, whose error is no ValueError
    RESULTS["p-values"].save(tmp_path / "saved.npz")
    with (
        zipfile.ZipFile(tmp_path / "saved.npz") as saved,
        zipfile.ZipFile(tmp_path / "damaged.npz", "w") as damaged,
    ):
        for entry in saved.namelist():
            damaged.writestr(entry, saved.read(entry).replace(b"}", b"("))
    with pytest.raises(ValueError, match=r"damaged\.npz cannot be read"):
        fab.load(tmp_path / "damaged.npz")


@pytest.mark.parametrize("content", [b"", b"theta,estimate\n0,0.9\n"], ids=["empty", "text"])
def test_a_file_that_is_no_archive_is_refused(content, tmp_path):
    (tmp_path / "table.csv").write_bytes(content)
    with pytest.raises(ValueError, match=r"table\.csv cannot be read as a result"):
        fab.load(tmp_path / "table.csv")


def test_the_shapes_of_the_bins_of_a_report_must_agree():
    options = {"theta": [[0.0]], "estimate": [0.9], "lower": None, "upper": None, "level": 0.9}
    bins = fab.CoverageBins(([0.5],), [3], [1.0], [0.3], [1.0])
    with pytest.raises(ValueError, match=r"bins\.size must have shape \(2,\), one value per cell"):
        fab.CoverageReport(**options, bins=bins)
    with pytest.raises(TypeError, match=r"bins\.size must be integers"):
        fab.CoverageReport(**options, bins=bins._replace(size=[1.5, 2.0]))


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")
def test_the_files_of_format_1_stay_readable():
    # written when the format was made: a change of the entries needs a new format number
    options = {"names": ["mass"], "support": [0, np.inf]}
    grid = fab.Grid([[0.0], [1.0], [4.0]], weights=[1, 2, 4], **options)
    bins = fab.CoverageBins(([0.5],), [3, 5], [1, 0.6], [0.3, 0.2], [1, 1])
    report = fab.CoverageReport([[0.0], [1.0]], [0.9, 0.7], [0.8, 0.6], [1, 0.8], 0.9, bins)
    report._counts = np.array([8, 3, 5]), np.array([6, 3, 3])
    for name, result in (
        ("sets-1.npz", fab.PValues([[0.05, 0.3, 0.7]], grid).sets([0.5, 0.9])),
        ("pvalues-1.npz", fab.PValues([[0.3, 0.7]], fab.Grid.regular([0, 1], 2, **options))),
        ("coverage-1.npz", report),
        ("sampled-1.npz", _sampled()),
    ):
        _same(fab.load(SAVED / name), result)
