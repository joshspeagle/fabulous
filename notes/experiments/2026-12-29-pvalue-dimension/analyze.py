"""The tables of the decision, from run.jsonl. Run: python <this file> > analyze.out"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LEVELS = (0.68, 0.9, 0.95)


def main():
    path = Path(__file__).parent / "run.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    cases = defaultdict(lambda: defaultdict(list))
    for record in sorted(records, key=lambda record: record["seed"]):
        cases[record["name"], record["n"]][record["variant"]].append(record)
    print(
        "Worst deficit, mean (sd) over seeds. At 0.90: the excess over quantile's mean, and\n"
        "the bound, quantile's sd. Against present: the paired difference (standard error)."
    )
    for (name, n), fits in sorted(cases.items()):
        print(f"\n{name}, {n:,} pairs")
        deficits = {
            variant: np.array([fit["deficit"] for fit in fits[variant]]) for variant in fits
        }
        quantile = deficits["quantile"][:, 1]
        for variant in ["quantile", "present", *sorted(set(fits) - {"quantile", "present"})]:
            deficit = deficits[variant]
            cells = [
                f"{level}: {mean:.3f} ({sd:.3f})"
                for level, mean, sd in zip(
                    LEVELS, deficit.mean(axis=0), deficit.std(axis=0, ddof=1), strict=True
                )
            ]
            line = f"  {variant:10} {len(deficit):2} seeds  " + "  ".join(cells)
            if variant != "quantile":
                excess, bound = deficit[:, 1].mean() - quantile.mean(), quantile.std(ddof=1)
                line += f"  excess {excess:+.3f}, bound {bound:.3f}: "
                line += "pass" if excess <= bound else "fail"
            if variant not in ("quantile", "present"):
                change = deficit - deficits["present"]
                error = change.std(axis=0, ddof=1) / np.sqrt(len(change))
                line += "  against present " + " ".join(
                    f"{c:+.3f} ({e:.3f})" for c, e in zip(change.mean(axis=0), error, strict=True)
                )
            seconds = np.median([fit["seconds"] for fit in fits[variant]])
            mean = np.mean([fit["mean"][1] for fit in fits[variant]]) - LEVELS[1]
            print(line + f"  mean {mean:+.4f}  {seconds:.1f} s")


if __name__ == "__main__":
    main()
