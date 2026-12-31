"""Tables and verdicts of the README from run.jsonl."""

import collections
import json
import pathlib
from typing import Any

import numpy as np
from scipy import stats

RECORDS = pathlib.Path(__file__).with_name("run.jsonl")
SEEDS, LIMIT = 5, 0.005
MAIN = [f"{shape}-{q}" for q in (2, 3) for shape in ("inside", "edge", "two")]
OTHERS = ["onoff-1", "flat-2", "flat-3", "edge-2-wider", "edge-3-wider"]
ARMS = ("grid", "points", "points-clipped", "refine-1", "refine-4", "search")
FUNCTIONS = ("quantile", "pvalue", "pvalue at x")

Key = tuple[str, str, str, int]
Table = dict[Key, list[dict[str, Any]]]


def load() -> Table:
    """The records of each (case, function, arm, budget), in order of the seeds."""
    table: Table = collections.defaultdict(list)
    records = [json.loads(line) for line in RECORDS.read_text().splitlines()]
    for r in sorted(records, key=lambda r: r["seed"]):
        table[r["case"], r["function"], r["arm"], r.get("budget", 0)].append(r)
    wrong = {key: len(rows) for key, rows in table.items() if len(rows) != SEEDS}
    if wrong:
        print(f"INCOMPLETE: {len(wrong)} groups without {SEEDS} fits, such as {list(wrong)[:3]}")
    return table


def worst(rows: list[dict[str, Any]]) -> np.ndarray:
    """The worst loss over θ of each fit, averaged over the repeats of a random method."""
    return np.array([np.mean(r["worst_loss"]) for r in rows])


def spread(values: np.ndarray) -> tuple[float, float]:
    """The mean over fits and its standard error."""
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))


def upper(values: np.ndarray) -> float:
    """The one-sided 95% upper limit of the mean."""
    mean, error = spread(values)
    return mean + float(stats.t(len(values) - 1).ppf(0.95)) * error


def cell(rows: list[dict[str, Any]], key: str = "worst_loss") -> str:
    """Mean ± standard error over fits."""
    values = worst(rows) if key == "worst_loss" else np.array([r[key] for r in rows])
    mean, error = spread(values)
    return f"{mean:.4f} ± {error:.4f}"


def budget_of(case: str) -> int:
    """The budget of the main comparison."""
    return 25 if case.startswith("onoff") else 625


def criterion_1(table: Table) -> None:
    """Upper limits of the mean worst loss, and the verdict of each method."""
    for function in FUNCTIONS:
        print(f"\n{function}: mean worst loss ± SE [upper 95% limit] (largest single loss)")
        for arm in ARMS:
            print(f"  {arm}")
            for case in MAIN + OTHERS:
                rows = table[case, function, arm, budget_of(case)]
                limit, largest = upper(worst(rows)), max(max(r["worst_loss"]) for r in rows)
                verdict = "" if case not in MAIN else "pass" if limit < LIMIT else "FAIL"
                print(f"    {case:13} {cell(rows)} [{limit:.4f}] ({largest:.4f}) {verdict}")
    print("\nCriterion 1, cases passed of 6 for each function, and the largest upper limit")
    for arm in ARMS:
        counts = []
        for function in FUNCTIONS:
            limits = [upper(worst(table[case, function, arm, 625])) for case in MAIN]
            counts.append(f"{function} {sum(x < LIMIT for x in limits)}/6 ({max(limits):.4f})")
        print(f"  {arm:15}", "; ".join(counts))


def fixed_grids(table: Table) -> None:
    """The same verdict for grids of 9 and 15 per axis, whatever they cost."""
    print("\nGrids of 9 and 15 per axis: mean worst loss ± SE [upper 95% limit]")
    for function in FUNCTIONS:
        for k in (9, 15):
            for case in [*MAIN, "onoff-1"]:
                size = k if case == "onoff-1" else k ** int(case[-1])
                if rows := table.get((case, function, f"grid-{k}", size)):
                    limit = upper(worst(rows))
                    verdict = "pass" if limit < LIMIT else "FAIL"
                    print(f"  {function:12}{k:3} {case:9} {cell(rows)} [{limit:.4f}] {verdict}")


def criterion_2(table: Table) -> None:
    """The paired difference with the clipped points for "quantile" at q = 3."""
    print('\nCriterion 2: "quantile", q = 3, mean worst loss over the three cases')

    def per_seed(arm: str) -> np.ndarray:
        cases = [worst(table[case, "quantile", arm, 625]) for case in MAIN if case.endswith("3")]
        return np.mean(cases, axis=0)

    base = per_seed("points-clipped")
    for arm in ARMS:
        mean, error = spread(per_seed(arm))
        line = f"  {arm:15} {mean:.4f} ± {error:.4f}"
        if arm != "points-clipped":
            gain, gain_error = spread(base - per_seed(arm))
            line += f"; lower than points-clipped by {gain:.4f} ± {gain_error:.4f}"
        print(line)


def criterion_3(table: Table) -> None:
    """Length of the sets relative to a grid of 9 per axis, and the coverage."""
    print("\nCriterion 3: length relative to a grid of 9 per axis")
    for function in FUNCTIONS[:2]:
        for case in MAIN + OTHERS[1:]:
            q = int(case.split("-")[1])
            base = np.array([r["length"] for r in table[case, function, "grid-9", 9**q]])
            line = []
            for arm in ("grid", "refine-4", "search", "reference"):
                rows = table[case, function, arm, 0 if arm == "reference" else 625]
                mean, error = spread(np.array([r["length"] for r in rows]) / base)
                line.append(f"{arm} {mean:.3f} ± {error:.3f}")
            print(f"  {function:9}{case:13}", "; ".join(line))


def learning(table: Table) -> None:
    """Exact coverage at the least favorable ν, worst over θ and mean over θ."""
    print("\nCoverage at the least favorable ν: worst θ | mean over θ (share of maxima on a face)")
    for function in FUNCTIONS[:2]:
        for case in MAIN + OTHERS:
            q = int(case.split("-")[1])
            print(f"  {function} {case}")
            shown = [("at-peak", 0), ("grid-9", 9**q), ("grid", budget_of(case))]
            for arm, budget in [*shown, ("search", budget_of(case)), ("reference", 0)]:
                rows = table.get((case, function, arm, budget))
                if rows:
                    faces = np.mean([r.get("faces", np.nan) for r in rows])
                    text = f"{cell(rows, 'coverage_worst')} | {cell(rows, 'coverage_mean')}"
                    print(f"    {arm:10} {text}  length {cell(rows, 'length')} ({faces:.2f})")


def budgets(table: Table) -> None:
    """The mean worst loss by budget, and the fixed grids."""
    print("\nWorst loss by evaluations")
    for function in FUNCTIONS[:2]:
        for q in (2, 3):
            print(f"  {function}, q = {q}: ", ", ".join(c for c in MAIN if c.endswith(str(q))))
            keys = {(a, b) for (c, f, a, b) in table if c == f"inside-{q}" and f == function and b}
            for arm, budget in sorted(keys, key=lambda k: (k[1], k[0])):
                cases = [case for case in MAIN if case.endswith(str(q))]
                cells = [cell(table[case, function, arm, budget]) for case in cases]
                print(f"    {arm:15}{budget:5}  " + "  ".join(cells))
    for function in FUNCTIONS[2:]:
        for case in MAIN:
            rows = table[case, function, "grid-9", 9 ** int(case[-1])]
            print(f"  {function} {case} grid-9 {cell(rows)}")


def references(table: Table) -> None:
    """How well the reference is known."""
    print("\nReference: largest difference in coverage between its two searches, over fits and θ;")
    print("values of θ (of 105) where the dense grid or a method found more, and the largest gain")
    for function in FUNCTIONS[:2]:
        for case in MAIN + OTHERS:
            rows = table[case, function, "reference", 0]
            floor = max(r["halves_differ"] for r in rows)
            grid, arm = (sum(r[k] for r in rows) for k in ("raised_by_grid", "raised_by_arm"))
            gain = max(r["raise"] for r in rows)
            print(f"  {function:9}{case:13} {floor:.5f}; {grid}; {arm}; {gain:.5f}")
    deepest = max(r.get("beyond_range", 0) for rows in table.values() for r in rows)
    print(f"  p-values at x: share of θ rejected at the deepest loss read, at most {deepest:.3f}")


def gradients(table: Table) -> None:
    """The search with and without gradients on `two` at q = 3."""
    print("\nGradients, two-3: mean worst loss ± SE (largest single loss)")
    for function in FUNCTIONS[:2]:
        for arm in ("search", "climb-3", "climb-1"):
            line = []
            for budget in (100, 225, 625):
                rows = table["two-3", function, arm, budget]
                largest = max(max(r["worst_loss"]) for r in rows)
                line.append(f"{budget}: {cell(rows)} ({largest:.4f})")
            print(f"  {function:9}{arm:8}", "; ".join(line))


def main() -> None:
    """Print every table."""
    table = load()
    criterion_1(table)
    fixed_grids(table)
    criterion_2(table)
    criterion_3(table)
    learning(table)
    budgets(table)
    references(table)
    gradients(table)


if __name__ == "__main__":
    main()
