"""Applies the criteria of README.md to run.jsonl and alternative.jsonl and writes the
tables of analyze.out.

The worst coverage is the minimum over θ of the exact local coverage. A difference is the
worst coverage with a new target minus that with the present one, on one seed's calibration
pairs, so a negative one is a loss.

Run from the repository root:
PYTHONPATH=src:. python <this file> > <this directory>/analyze.out
"""

import json
from pathlib import Path

import numpy as np
import run
from alternative import NAMES
from scipy import stats

from tests import exact_coverage as ec

HERE = Path(__file__).parent
METHODS = ("quantile", "quantile_conformal")
CASES = tuple(name for name in ec.EXAMPLES + ec.HARD if name != "scale")
BOUND = 0.85  # of the mean worst coverage of 90% sets on "scale"
SIGNIFICANCE = 0.05
SEEDS = range(10)
SEEN_FIRST = 3  # the seeds of the first look, 0 to 2, came before the criteria's readings


def read(name):
    # {(learner, method, n, name, target): {seed: record}}
    records = {}
    for line in (HERE / name).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        key = (r["learner"], r["method"], r["n"], r["name"], r["target"])
        records.setdefault(key, {})[r["seed"]] = r
    return records


def paired(records, cell, field, j, target="normal_scores"):
    # the field at level j with the present target and with the new one, on the seeds that
    # both have, (2, seeds)
    arms = [records.get((*cell, t), {}) for t in ("present", target)]
    seeds = sorted(arms[0].keys() & arms[1].keys())
    return np.array([[np.atleast_1d(arm[s][field])[j] for s in seeds] for arm in arms], float)


def loss_pvalue(difference):
    # the one-sided paired t test of a loss: small where the mean difference is negative
    if np.ptp(difference) == 0:
        # an identical difference on every seed has no spread to test against
        return float(difference[0] >= 0)
    return float(stats.ttest_1samp(difference, 0, alternative="less").pvalue)


def holm(p):
    # Holm's adjusted p-values: the largest over i ≤ j of (m − i + 1) p₍ᵢ₎
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
    return np.minimum(adjusted, 1)[np.argsort(order)]


def family(records, cells, j, target="normal_scores"):
    # one row for each cell with at least two paired seeds
    rows = []
    for cell in cells:
        values = paired(records, cell, "worst", j, target)
        if values.shape[1] < 2:
            continue
        d = values[1] - values[0]
        error = paired(records, cell, "error", j, target).mean(axis=1)
        size = paired(records, cell, "size", j, target).mean(axis=1)
        sem = d.std(ddof=1) / np.sqrt(len(d))
        rows.append([cell, len(d), *values.mean(axis=1), d.mean(), sem, loss_pvalue(d)])
        rows[-1] += [error[1] - error[0], size[1] / size[0]]
    adjusted = holm([row[6] for row in rows])
    return [[*row, p] for row, p in zip(rows, adjusted, strict=True)]


def print_family(rows):
    print(
        "| learner | method | n | case | seeds | present | new | difference (se) | p "
        "| Holm | mean absolute error, difference | size, ratio |"
    )
    print("|---" * 12 + "|")
    for (learner, method, n, name), seeds, a, b, d, sem, p, error, size, adjusted in rows:
        print(
            f"| {learner} | {method} | {n:,} | {name} | {seeds} | {a:.3f} | {b:.3f} "
            f"| {d:+.4f} ({sem:.4f}) | {p:.4f} | {adjusted:.4f} | {error:+.4f} | {size:.3f} |"
        )


def average(records, cells, j):
    # the mean over the seeds of each seed's average difference over the cells, whose pairs
    # come from the same draws, and its standard error; an unfinished run may lack the last
    # seeds of some cells
    differences = [np.diff(paired(records, cell, "worst", j), axis=0)[0] for cell in cells]
    seeds = min(map(len, differences))
    values = np.mean([d[:seeds] for d in differences], axis=0)
    return values.mean(), values.std(ddof=1) / np.sqrt(seeds)


def criteria(records, seeds):
    # prints the tables of the default network and the verdict of each criterion
    records = {
        key: {seed: r for seed, r in arm.items() if seed in seeds} for key, arm in records.items()
    }
    planned = {
        (learner, method, n, name, target, seed)
        for name, method, n, learner, seed in run.jobs("reduced", len(SEEDS))
        for target in ("present", "normal_scores")
        if seed in seeds
    }
    missing = len(planned - {(*key, seed) for key, arm in records.items() for seed in arm})
    sizes = sorted({key[2] for key in records if key[0] == "network"})
    verdicts = {}

    print(f"\n### 1. The mean worst coverage of 90% sets on scale, bound {BOUND}")
    print("| method | n | present | normal scores | each seed |\n" + "|---" * 5 + "|")
    for method in METHODS:
        for n in sizes:
            a, b = paired(records, ("network", method, n, "scale"), "worst", 1)
            if not len(b):
                continue
            each = " ".join(f"{value:.3f}" for value in b)
            print(f"| {method} | {n:,} | {a.mean():.3f} | {b.mean():.3f} | {each} |")
            if n == 10_000:
                verdicts[f"1, scale, {method}, 10,000 pairs"] = b.mean() >= BOUND

    cells = [
        ("network", method, n, name)
        for method in METHODS
        for n in sizes
        for name in CASES
        if ("network", method, n, name, "present") in records
    ]
    for j, level in enumerate(ec.LEVELS):
        print(f"\n### 2. The other cases at {level}")
        rows = family(records, cells, j)
        print_family(rows)
        lost = [row[0] for row in rows if row[-1] < SIGNIFICANCE]
        verdicts[f"2, no significant loss at {level}, {len(rows)} comparisons"] = not lost
        for method in METHODS:
            chosen = [cell for cell in cells if cell[1] == method]
            mean, sem = average(records, chosen, j)
            without = average(records, [cell for cell in chosen if cell[3] != "edge"], j)
            print(
                f"average difference, {method}: {mean:+.4f} ({sem:.4f}), "
                f"without edge {without[0]:+.4f} ({without[1]:.4f})"
            )
            if level == 0.9:
                verdicts[f"3, the average does not fall, {method} at 0.9"] = mean >= 0

    print("\n### The criteria")
    for name, passed in verdicts.items():
        # a pass needs every planned fit
        verdict = f"unfinished, {missing} fits missing" if missing else "pass" if passed else "FAIL"
        print(f"- {name}: {verdict}")


def main():
    records = read("run.jsonl")
    print(f"# Seeds 0 to {SEEDS[-1]}")
    criteria(records, SEEDS)
    print(f"\n# Seeds {SEEN_FIRST} to {SEEDS[-1]}, without those of the first look")
    criteria(records, SEEDS[SEEN_FIRST:])

    print('\n# A scale fitted as a function of θ, "quantile", 10,000 pairs')
    records |= read("alternative.jsonl")
    cells = [("network", "quantile", 10_000, name) for name in NAMES]
    for target in ("normal_scores", "local_scale"):
        a, b = paired(records, cells[NAMES.index("scale")], "worst", 1, target)
        each = " ".join(f"{value:.3f}" for value in b)
        print(f"\n## {target}\non scale at 0.9: {a.mean():.3f} → {b.mean():.3f}, {each}")
        for j, level in enumerate(ec.LEVELS):
            print(f"\n### {target} at {level}")
            print_family(family(records, [cell for cell in cells if cell[3] != "scale"], j, target))

    print("\n# The other learners, 10,000 pairs, which do not decide")
    others = sorted({key[:4] for key in records if key[0] != "network"})
    for j, level in enumerate(ec.LEVELS):
        for learner in ("linear", "boosting"):
            print(f"\n### {learner} at {level}")
            print_family(family(records, [c for c in others if c[0] == learner], j))

    print("\n# The mean CPU seconds of a fit\n| learner | method | n | target | seconds |")
    print("|---" * 5 + "|")
    for group in sorted({(*key[:3], key[4]) for key in records}):
        seconds = [
            r["seconds"]
            for key, arm in records.items()
            if (*key[:3], key[4]) == group
            for r in arm.values()
        ]
        learner, method, n, target = group
        print(f"| {learner} | {method} | {n:,} | {target} | {np.mean(seconds):.1f} |")


if __name__ == "__main__":
    main()
