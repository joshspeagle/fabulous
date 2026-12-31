"""Tables of the README from run.jsonl: the two criteria, the volumes and the unseen values.

Run from the repository root: python notes/experiments/2026-12-31-randomized-pvalue/analyze.py
The first five seeds decide the criteria; all twenty give the second estimate.
"""

import json
import pathlib
from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

LEVELS = (0.68, 0.90, 0.95)
DECIDING = range(10, 15)
RECORDS = pathlib.Path(__file__).with_name("run.jsonl")


def estimate(values: FloatArray) -> tuple[float, float]:
    """The mean over fits and its standard error."""
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))


def column(records: list[dict[str, Any]], sets: str, name: str, level: int) -> FloatArray:
    """One measure of one kind of sets at one level, for each fit."""
    return np.array([record[sets][name][level] for record in records])


def table(example: str, records: list[dict[str, Any]]) -> tuple[int, int, int]:
    """Print the rows of one example; return the cells and the failures of each criterion."""
    records = [record for record in records if record["example"] == example]
    (exact,) = [record for record in records if record["pairs"] is None]
    print(f"\n{example}, exact sets")
    for level, nominal in enumerate(LEVELS):
        plain, random = exact["plain"], exact["randomized"]
        print(
            f"  {nominal:.2f}: mean {plain['mean'][level]:.4f} -> {random['mean'][level]:.4f}, "
            f"worst {plain['worst'][level]:.4f} -> {random['worst'][level]:.4f}, "
            f"volume {plain['volume'][level]:.4f} -> {random['volume'][level]:.4f}"
        )
    cells, first, second = 0, 0, 0
    for pairs in (2_000, 10_000, 50_000):
        fits = [record for record in records if record["pairs"] == pairs]
        five = [record for record in fits if record["seed"] in DECIDING]
        print(f"{example}, {pairs} pairs, {len(five)} deciding fits, {len(fits)} in all")
        for level, nominal in enumerate(LEVELS):
            drop_exact = exact["plain"]["worst"][level] - exact["randomized"]["worst"][level]
            cells += 1
            for label, group in (("five", five), ("all", fits)):
                mean, mean_se = estimate(column(group, "randomized", "mean", level))
                drops = column(group, "plain", "worst", level) - column(
                    group, "randomized", "worst", level
                )
                drop, drop_se = estimate(drops)
                passed = abs(mean - nominal) <= 3 * mean_se, drop - drop_exact <= 2 * drop_se
                if label == "five":
                    first, second = first + (not passed[0]), second + (not passed[1])
                plain = estimate(column(group, "plain", "mean", level))[0]
                worst_plain, worst_plain_se = estimate(column(group, "plain", "worst", level))
                worst, worst_se = estimate(column(group, "randomized", "worst", level))
                errors = [column(group, sets, "error", level) for sets in ("plain", "randomized")]
                volumes = column(group, "randomized", "volume", level) / column(
                    group, "plain", "volume", level
                )
                ratio, ratio_se = estimate(volumes)
                cautious = column(group, "cautious", "mean", level) - column(
                    group, "randomized", "mean", level
                )
                print(
                    f"  {nominal:.2f} {label:4}: mean {plain:.4f} -> {mean:.4f} ({mean_se:.4f}) "
                    f"z {(mean - nominal) / mean_se:+.1f} {'pass' if passed[0] else 'FAIL'}; "
                    f"worst {worst_plain:.4f} ({worst_plain_se:.4f}) -> {worst:.4f} "
                    f"({worst_se:.4f}), D {drop:.4f} ({drop_se:.4f}) exact {drop_exact:.4f} "
                    f"z {(drop - drop_exact) / drop_se:+.1f} {'pass' if passed[1] else 'FAIL'}, "
                    f"D > 0 in {(drops > 0).sum()}; "
                    f"|C - nominal| {errors[0].mean():.4f} -> {errors[1].mean():.4f}; "
                    f"volume ratio {ratio:.4f} ({ratio_se:.4f}); "
                    f"cautious {cautious.max():+.1e}"
                )
        print(
            f"  above the largest atom: probability {np.mean([r['unseen_mean'] for r in fits]):.1e}"
            f" on average, {max(r['unseen_most'] for r in fits):.1e} at most; "
            f"largest p-value {max(r['unseen_pvalue'] for r in fits):.4f}"
        )
    return cells, first, second


def main() -> None:
    lines = RECORDS.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    counts = [table(example, records) for example in ("counting", "onoff")]
    cells, first, second = np.sum(counts, axis=0)
    print(f"\ncriterion 1 fails in {first} and criterion 2 in {second} of {cells} cells")
    print(f"CPU: {sum(record.get('cpu', 0) for record in records) / 60:.0f} minutes")


if __name__ == "__main__":
    main()
