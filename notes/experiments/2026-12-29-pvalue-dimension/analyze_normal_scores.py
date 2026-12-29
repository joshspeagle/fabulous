"""The table of the addition in README.md, from the four .jsonl files of fits.

Run: python <this file> > normal_scores.out
"""

import json
from pathlib import Path

import numpy as np
from analyze_diagnosis import EDGE

HERE = Path(__file__).parent


def lowest(file, **values):
    # the lowest coverage of 90% sets of each fit whose record has these values, by fit or seed:
    # over the grid and, where the record holds the coverage, more than 0.5 inside the range
    lines = (HERE / file).read_text(encoding="utf-8").splitlines()
    records = [record for record in map(json.loads, lines) if values.items() <= record.items()]
    if "part" in values:
        records.sort(key=lambda record: record["fit"])
        coverage = np.array([record["coverage"] for record in records])
        return {"all": coverage.min(axis=1), "inside": coverage[:, ~EDGE].min(axis=1)}
    records.sort(key=lambda record: record["seed"])
    return {"all": 0.9 - np.array([record["deficit"][1] for record in records])}


def main():
    cases = {
        "heteroscedastic_2d, 10,000 pairs": (
            lowest("normal_scores.jsonl", part="quantile"),
            lowest("diagnose.jsonl", part="pvalue"),
        ),
        "heteroscedastic_2d, 20,000 pairs": (
            lowest("normal_scores.jsonl", part="quantile_20k"),
            lowest("normal_scores.jsonl", part="pvalue_20k"),
        ),
    }
    for name in ("nuisance", "smooth_nuisance"):
        cases[f"{name}, 20,000 pairs"] = (
            lowest("normal_scores_nuisance.jsonl", name=name, variant="quantile"),
            lowest("run.jsonl", name=name, variant="present"),
        )
    print(
        "The lowest coverage of 90% sets, mean (sd) over calibration sets, and the mean of the\n"
        'paired difference (standard error). "quantile" fits the normal scores (#202).'
    )
    for case, (quantile, pvalue) in cases.items():
        for points in quantile:
            both = np.array([quantile[points], pvalue[points]])
            (q, p), (q_sd, p_sd) = both.mean(axis=1), both.std(axis=1, ddof=1)
            difference = both[0] - both[1]
            error = difference.std(ddof=1) / np.sqrt(len(difference))
            print(
                f"{case:33} {points:6} {len(difference):2} sets  quantile {q:.3f} ({q_sd:.3f})  "
                f"pvalue {p:.3f} ({p_sd:.3f})  difference {difference.mean():+.3f} ({error:.3f})"
            )


if __name__ == "__main__":
    main()
