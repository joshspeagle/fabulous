"""Record the legacy outputs of `cases.compute()` and their manifest.

Run once, from the repository root, on the commit that merged `lf2i` 0.4.2:
`python tests/golden/record.py`. Rerunning overwrites the records; do it only with a
decision that says why.
"""

import hashlib
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))

import cases  # noqa: E402

TOLERANCE = 1e-12  # relative and absolute: deterministic float64 arithmetic (test-plan §5)

NOTES = {
    "posterior": "legacy orientation: larger means more agreement; fabulous negates it (spec S1)",
    "posterior_prior_ratio": "legacy computes log(exp(a) / exp(b)) (D-20); recorded at moderate log densities, where it equals a - b to rounding",
    "neyman_pvalues": "legacy accepts p >= alpha; fabulous accepts p > alpha (spec §1); equal unless a p-value equals alpha exactly",
    "split_conformal": "legacy p-value convention matches spec §7.4",
}


def main():
    outputs = cases.compute()
    np.savez(HERE / "legacy_outputs.npz", **outputs)
    manifest = {
        "source": "lf2i 0.4.2 (tag upstream-0.4.2) merged into fabulous",
        "seed": cases.SEED,
        "tolerance": TOLERANCE,
        "notes": NOTES,
        "outputs": {name: {"shape": list(v.shape), "sha256": hashlib.sha256(v.tobytes()).hexdigest()}
                    for name, v in sorted(outputs.items())},
    }
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
