import json

import numpy as np
import pytest

from . import cases

MANIFEST = json.loads(cases.MANIFEST.read_text())


@pytest.fixture(scope="module")
def recorded():
    with np.load(cases.OUTPUTS) as data:
        return {name: data[name] for name in data.files}


@pytest.fixture(scope="module")
def computed():
    return cases.compute()


def test_recorded_outputs_match_their_manifest_hashes(recorded):
    assert sorted(recorded) == sorted(MANIFEST["outputs"])
    for name, value in recorded.items():
        assert cases.digest(value) == MANIFEST["outputs"][name]["sha256"], name


def test_every_computed_output_is_recorded(recorded, computed):
    assert sorted(computed) == sorted(recorded)


@pytest.mark.parametrize("name", sorted(MANIFEST["outputs"]))
def test_legacy_code_reproduces_its_recorded_output(name, recorded, computed):
    if recorded[name].dtype == bool:
        np.testing.assert_array_equal(computed[name], recorded[name])
    else:
        tol = MANIFEST["tolerance"]
        np.testing.assert_allclose(computed[name], recorded[name], rtol=tol, atol=tol)
