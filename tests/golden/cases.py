"""The inputs of the golden outputs of `lf2i` 0.4.2, recorded with the legacy code before
milestone 3.8 removed it.

`legacy_outputs.npz` holds the outputs and `manifest.json` their hashes, the seed, the
tolerance and the recorded differences of fabulous, each with its decision. They are
frozen: the code that recorded them is in the history, at the commit that recorded them.
"""

import hashlib
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).parent
OUTPUTS, MANIFEST = HERE / "legacy_outputs.npz", HERE / "manifest.json"
SEED = 20261205
# relative and absolute, for float outputs: deterministic float64 arithmetic (test-plan §5)
TOLERANCE = 1e-12
PRIOR_SCALE, NOISE = 2.0, 0.5


def digest(array):
    header = f"{array.dtype.str}{array.shape}".encode()
    return hashlib.sha256(header + np.ascontiguousarray(array).tobytes()).hexdigest()


def inputs():
    """Return a dict of the seeded inputs of every recorded computation, in draw order."""
    rng = np.random.default_rng(SEED)
    data = {"grid_1d": np.linspace(-3, 3, 61).reshape(-1, 1)}
    data["mean_1d"], data["var_1d"] = rng.normal(size=8), rng.uniform(0.2, 2.0, size=8)
    data["theta_1d"] = rng.normal(size=8)
    g = np.linspace(-2, 2, 11)
    data["grid_2d"] = np.stack(np.meshgrid(g, g, indexing="ij"), axis=-1).reshape(-1, 2)
    data["means_2d"] = rng.normal(size=(5, 1, 2))
    a = rng.normal(size=(5, 2, 2))
    data["covs_2d"] = a @ a.transpose(0, 2, 1) + 0.5 * np.eye(2)
    data["theta_2d"] = rng.normal(size=(5, 2))
    data["x"], data["theta"] = rng.normal(size=(6, 1)), rng.normal(size=(6, 1))
    data["t"] = rng.normal(size=(4, 61))
    data["critical"], data["p"] = rng.normal(size=61), rng.uniform(size=(4, 61))
    data["calib_theta"], data["calib_x"] = rng.normal(size=(200, 1)), rng.normal(size=(200, 1))
    data["conformal_x"] = rng.normal(size=(3, 1))
    return data
