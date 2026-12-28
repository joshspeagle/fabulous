"""One fit of run.py, in a process of its own so that its peak memory is its own.

It takes one argument, the JSON list [example, method, pairs, seed, levels], and prints one
JSON object: the measurements, or the message with which the package refuses the example or
the method. The package is the one that PYTHONPATH names, and the harness is
`tests/exact_coverage.py` of the working tree whatever the package's commit.
"""

import hashlib
import json
import resource
import sys
import time

import numpy as np

import fabulous
from tests import exact_coverage as cases


def peak_memory() -> float:
    """The largest resident memory of the process so far, in MB."""
    # ru_maxrss is in bytes on macOS and in KiB elsewhere
    unit = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 1e6


def main() -> None:
    name, method, n, seed, levels = json.loads(sys.argv[1])
    levels = np.array(levels)
    start = time.perf_counter()
    try:
        calibrator = cases.calibrate(name, method, n, seed, levels=levels)
    except (TypeError, ValueError) as error:  # the package's errors on an argument
        print(json.dumps({"package": fabulous.__file__, "refused": str(error)}))
        return
    fitted, fit_memory = time.perf_counter(), peak_memory()
    covered, weights = cases.evaluate(name, calibrator, levels)
    evaluated, memory = time.perf_counter(), peak_memory()
    theta, x, _ = cases.simulate(cases.example(name)[0], n, seed)
    record = {
        "package": fabulous.__file__,
        "simulations": hashlib.sha256(theta.tobytes() + x.tobytes()).hexdigest(),
        "worst": covered.min(axis=0).tolist(),
        "mean": (weights @ covered).tolist(),
        "costs": [fitted - start, evaluated - fitted, fit_memory, memory],
    }
    print(json.dumps(record))


if __name__ == "__main__":
    main()
