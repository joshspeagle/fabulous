"""Tables and verdicts from the records of `run.py` (#106)."""

import collections
import json
import math
import pathlib
from typing import Any

import cases
import numpy as np
from numpy.typing import NDArray

HERE = pathlib.Path(__file__).parent
METHODS = ("draws", "rays", "tree", "grid")
DECIDING = ("matched-5", "correlated-5", "wrong-5", "strong-prior-5")
ORDER = (
    *(f"matched-{p}" for p in (1, 2, 3, 4, 5, 10)),
    *("matched-5 (31,250)", "correlated-5", "wrong-5", "strong-prior-5", "fitted"),
    *("ring", "pieces", "hidden-piece"),
)
Lines = list[dict[str, Any]]


def load() -> dict[tuple[str, str], Lines]:
    """The records by case and method."""
    found: dict[tuple[str, str], Lines] = collections.defaultdict(list)
    for path in sorted((HERE / "raw").glob("*.jsonl")):
        for text in path.read_text().splitlines():
            line = json.loads(text)
            case = line["case"] + (" (31,250)" if line["budget"] == 31_250 else "")
            found[case, line["method"]].append(line)
    return found


def column(lines: Lines, name: str) -> NDArray[np.float64]:
    """One value of each record, NaN where it is missing."""
    return np.array([line.get(name, np.nan) for line in lines], np.float64)


def held(lines: Lines, name: str) -> NDArray[np.bool_]:
    """Whether each description holds the true θ, False where no set was found."""
    return np.array([bool(line.get(name, False)) for line in lines])


def loss(exact: NDArray[np.bool_], said: NDArray[np.bool_]) -> tuple[int, int, float, float, float]:
    """Misses, false members, and the loss with Agresti and Min's 95% interval."""
    n = len(exact)
    missed, false = int((exact & ~said).sum()), int((~exact & said).sum())
    b, c = missed + 0.5, false + 0.5
    center = (b - c) / (n + 2)
    half = 1.96 * math.sqrt(b + c - (b - c) ** 2 / (n + 2)) / (n + 2)
    return missed, false, (missed - false) / n, center - half, center + half


def mean(values: NDArray[np.float64]) -> str:
    """A mean with its standard error."""
    values = values[np.isfinite(values)]
    if not len(values):
        return "none"
    return f"{values.mean():.4f} ± {values.std(ddof=1) / math.sqrt(len(values)):.4f}"


def rms(values: NDArray[np.float64]) -> tuple[float, float]:
    """A root mean square with its standard error by the delta method."""
    values = values[np.isfinite(values)]
    if not len(values):
        return math.nan, math.nan
    root = math.sqrt(np.square(values).mean())
    error = np.square(values).std(ddof=1) / math.sqrt(len(values)) / (2 * root) if root else 0.0
    return root, float(error)


def volume_error(lines: Lines) -> NDArray[np.float64]:
    """The relative errors of the volume, −1 where no set was found and NaN for an empty set."""
    exact, estimate = column(lines, "volume"), column(lines, "estimate")
    estimate[[not line["found"] for line in lines]] = 0
    return np.divide(estimate, exact, out=np.full(len(exact), np.nan), where=exact > 0) - 1


def flagged(lines: Lines) -> NDArray[np.bool_]:
    """Whether a description raised any flag."""
    return np.array([any(line.get(f, 0) > 0 for f in ("edge", "few", "star")) for line in lines])


def main() -> None:
    """Print every table."""
    found = load()
    verdicts: dict[tuple[str, str], list[bool]] = {}
    print("COVERAGE LOSS (misses, false members, loss, 95% interval) and box loss")
    for case in ORDER:
        for method in METHODS:
            lines = found.get((case, method), [])
            if not lines:
                continue
            exact = held(lines, "exact")
            passes = []
            text = f"{case:19s} {method:5s} n {len(lines):5d} exact {exact.mean():.4f}"
            for name in ("stored", "reach"):
                b, c, value, low, high = loss(exact, held(lines, name))
                text += f" | {name} {b:3d} {c:3d} {value:+.4f} [{low:+.4f}, {high:+.4f}]"
                passes.append(high < 0.01)
            boxes = []
            for name in ("own", "searched"):
                missed, _, value, _, high = loss(exact, exact & held(lines, f"{name}_box"))
                text += f" | {name} box {missed:3d} {value:.4f} < {high:.4f}"
                boxes.append(high < 0.01 and np.nanmean(column(lines, f"{name}_error")) <= 0.02)
            print(text)
            passes += [rms(volume_error(lines))[0] <= 0.05, any(boxes)]
            verdicts[case, method] = passes
    print("\nVOLUME, INTERVALS (error of an end, in lengths) AND COST")
    for case in ORDER:
        for method in METHODS:
            lines = found.get((case, method), [])
            if not lines:
                continue
            error = volume_error(lines)
            root, spread = rms(error)
            print(
                f"{case:19s} {method:5s} volume rms {root:.4f} ± {spread:.4f} mean {mean(error)}"
                f" | own {mean(column(lines, 'own_error'))} searched"
                f" {mean(column(lines, 'searched_error'))} worst"
                f" {np.nanmax(column(lines, 'searched_worst'), initial=0):.3f}"
                f" | calls {column(lines, 'calls').mean():.0f}"
                f" max {column(lines, 'calls').max():.0f}"
                f" located {column(lines, 'located').mean():.0f}"
                f" seconds {mean(column(lines, 'seconds'))}"
                f" searching {np.nanmean(column(lines, 'searching')):.4f}"
            )
    print("\nFLAGS: raised, wrong (volume off by 10% or reach), and wrong ones that are flagged")
    for case in ORDER:
        for method in METHODS:
            lines = found.get((case, method), [])
            if not lines:
                continue
            raised, error = flagged(lines), np.abs(volume_error(lines))
            wrong = (np.nan_to_num(error) > 0.1) | (held(lines, "exact") != held(lines, "reach"))
            kinds = " ".join(
                f"{name} {(np.nan_to_num(column(lines, name)) > 0).mean():.3f}"
                for name in ("edge", "few", "star")
            )
            print(
                f"{case:19s} {method:5s} flagged {raised.mean():.4f} ({kinds}) wrong"
                f" {wrong.sum():4d} of {len(lines)}, flagged among them {(wrong & raised).sum()}"
            )
    print("\nVERDICTS: 1 stored, 1 reach, 2 volume, 3 intervals")
    for method in METHODS:
        for case in ORDER[:10]:
            words = " ".join("pass" if ok else "FAIL" for ok in verdicts[case, method])
            print(f"{method:5s} {case:19s} {words}")
        together = [all(verdicts[case, method][k] for case in DECIDING) for k in range(4)]
        print(
            f"{method:5s} all four at p = 5   {' '.join('pass' if k else 'FAIL' for k in together)}"
        )
    empty = [line for line in found["ring", "draws"] if line["volume"] == 0]
    missing = [line for line in found["ring", "draws"] if not line["found"]]
    both = sum(line["volume"] == 0 for line in missing)
    print("\nhidden-piece: both discs found by draws, by the distance of their centers")
    case, number = cases.CASES["hidden-piece"](), list(cases.CASES).index("hidden-piece")
    distance = np.array(
        [
            np.ptp(case.problem(np.random.default_rng([106, number, i]), 1).interval[0])
            - 2 * cases.Pieces.radius
            for i in range(500)
        ]
    )
    whole = volume_error(found["hidden-piece", "draws"]) > -0.25
    for low in range(0, 40, 4):
        rows = (distance >= low) & (distance < low + 4)
        print(f"  {low:2d} to {low + 4:2d}: {whole[rows].sum():3d} of {rows.sum():3d}")
    print(f"\nring: {len(empty)} empty sets, {len(missing)} reported as not found, {both} are both")


if __name__ == "__main__":
    main()
