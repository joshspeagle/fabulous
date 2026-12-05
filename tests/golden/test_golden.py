import hashlib
import json
import pathlib

import numpy as np
import pytest

pytest.importorskip("lf2i")
pytest.importorskip("torch")

from . import cases  # noqa: E402

HERE = pathlib.Path(__file__).parent
MANIFEST = json.loads((HERE / "manifest.json").read_text())


@pytest.fixture(scope="module")
def recorded():
    with np.load(HERE / "legacy_outputs.npz") as data:
        return {name: data[name] for name in data.files}


@pytest.fixture(scope="module")
def computed():
    return cases.compute()


def test_recorded_outputs_match_their_manifest_hashes(recorded):
    assert sorted(recorded) == sorted(MANIFEST["outputs"])
    for name, value in recorded.items():
        assert hashlib.sha256(value.tobytes()).hexdigest() == MANIFEST["outputs"][name]["sha256"], name


@pytest.mark.parametrize("name", sorted(MANIFEST["outputs"]))
def test_legacy_code_reproduces_its_recorded_output(name, recorded, computed):
    tol = MANIFEST["tolerance"]
    np.testing.assert_allclose(computed[name], recorded[name], rtol=tol, atol=tol)
