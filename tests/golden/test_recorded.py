import hashlib

import numpy as np

from . import cases


def _digest(array):
    header = f"{array.dtype.str}{array.shape}".encode()
    return hashlib.sha256(header + np.ascontiguousarray(array).tobytes()).hexdigest()


def test_recorded_outputs_match_their_manifest_hashes(recorded):
    expected = {name: output["sha256"] for name, output in cases.MANIFEST["outputs"].items()}
    assert {name: _digest(value) for name, value in recorded.items()} == expected
