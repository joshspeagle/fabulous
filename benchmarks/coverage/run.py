"""Compare the coverage, time and memory of the working tree with those of a commit.

    python benchmarks/coverage/run.py --against main --seeds 5 --jobs 2

Both packages fit the calibration sets of `tests/exact_coverage.py`, each fit in a process
of its own, and their coverage is computed from the exact law of the statistic. README.md
says how to read the tables.
"""

import argparse
import io
import itertools
import json
import os
import platform
import signal
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MEASURED = ("src", "tests/exact_coverage.py", "benchmarks/coverage")  # what a run depends on
METHODS = ("quantile", "pvalue", "quantile_conformal")
COSTS = {"fit, s": 1, "evaluation, s": 1, "peak after fit, MB": 0, "peak, MB": 0}  # digits
Case = tuple[str, str, int, int]  # example, method, pairs, seed
Record = dict[str, Any]  # what worker.py prints


def git(*arguments: str) -> bytes:
    done = subprocess.run(["git", *arguments], cwd=ROOT, stdout=subprocess.PIPE, check=True)
    return done.stdout


def measure(source: Path, case: Case, levels: Sequence[float]) -> Record:
    """The record that worker.py prints for one case, fitted by the package in source."""
    path = os.pathsep.join([str(source), str(ROOT)])
    worker = Path(__file__).with_name("worker.py")
    done = subprocess.run(
        [sys.executable, str(worker), json.dumps([*case, list(levels)])],
        env={**os.environ, "PYTHONPATH": path},
        stdout=subprocess.PIPE,
        check=True,
        text=True,
    )
    record = json.loads(done.stdout)
    if not Path(record["package"]).resolve().is_relative_to(source.resolve()):
        raise RuntimeError(f"the worker imported {record['package']}, not the package in {source}")
    return record


def compare(against: Path, case: Case, levels: Sequence[float]) -> tuple[Record, Record]:
    """The records of the commit and of the working tree on the same simulations."""
    # one after the other in the same job, and in alternate order, so that other load on
    # the machine falls on both
    sources = [against, ROOT / "src"]
    order = [0, 1] if case[-1] % 2 == 0 else [1, 0]
    records = {side: measure(sources[side], case, levels) for side in order}
    refused = any("refused" in record for record in records.values())
    if not refused and records[0]["simulations"] != records[1]["simulations"]:
        raise RuntimeError(f"the two commits simulate different data for {case}")
    return records[0], records[1]


def row(group: Sequence[object], quantity: str, *cells: str) -> str:
    example, method, n = group
    return f"{example:20}{method:20}{n:>7}  {quantity:22}" + "".join(cells)


def report(
    group: tuple[str, str, int], pairs: list[tuple[Record, Record]], levels: Sequence[float]
) -> None:
    """Print the rows of one example, method and size from its pair of records per seed."""
    for side, records in zip(("commit", "tree"), zip(*pairs, strict=True), strict=True):
        reasons = [record["refused"] for record in records if "refused" in record]
        if reasons:
            print(row(group, f"skipped: the {side}'s package refuses it: {reasons[0]}"), flush=True)
            return

    def line(quantity: str, key: str, k: int, digits: int) -> None:
        old, new = np.array([[record[key][k] for record in pair] for pair in pairs]).T
        difference = new - old
        # nan for one seed
        error = difference.std(ddof=1) / np.sqrt(len(old)) if len(old) > 1 else np.nan
        means = f"{old.mean():9.{digits}f}{new.mean():9.{digits}f}{difference.mean():+9.{digits}f}"
        print(row(group, quantity, means, f" ({error:.{digits}f})"))

    for key in ("worst", "mean"):
        for k, level in enumerate(levels):
            line(f"{key} coverage, {level:g}", key, k, digits=4)
    for k, (name, digits) in enumerate(COSTS.items()):
        line(name, "costs", k, digits)
    sys.stdout.flush()


def main() -> None:
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    from benchmarks.calibrators.run import PACKAGES, processor, version
    from tests.exact_coverage import EXAMPLES, HARD, LEVELS

    every = (*EXAMPLES, *HARD)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--against", required=True, help="the commit to compare with")
    parser.add_argument("--examples", nargs="+", choices=every, default=every)
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--sizes", nargs="+", type=int, default=[10_000])
    parser.add_argument("--levels", nargs="+", type=float, default=LEVELS.tolist())
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=1, help="fits at a time")
    arguments = parser.parse_args()
    levels = sorted(set(arguments.levels))
    groups = list(itertools.product(arguments.examples, arguments.methods, arguments.sizes))
    cases = [(*group, seed) for group in groups for seed in range(arguments.seeds)]

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    commit = git("rev-parse", "--short", f"{arguments.against}^{{commit}}").decode().strip()
    head = git("rev-parse", "--short", "HEAD").decode().strip()
    changed = [path for path in MEASURED if git("status", "--porcelain", "--", path)]
    note = f" with uncommitted changes in {', '.join(changed)}" if changed else ""
    print(f"commit: {commit}\ntree: {head}{note}")
    print(f"machine: {processor()}, {os.cpu_count()} logical CPUs")
    print(f"threads per fit: {os.environ['OMP_NUM_THREADS']}")
    print(f"python: {platform.python_version()}")
    # the installed distribution of fabulous is neither of the two compared
    names = [name for name in PACKAGES if name != "fabulous-sbi"]
    print("versions: " + ", ".join(f"{name} {version(name)}" for name in names))
    print(f"jobs: {arguments.jobs}, seeds: {arguments.seeds}", flush=True)

    # a run that is terminated, or whose terminal closes, exits through the cleanup of the
    # temporary folder; nohup has the hangup ignored
    for number in (signal.SIGHUP, signal.SIGTERM):
        if signal.getsignal(number) != signal.SIG_IGN:
            signal.signal(number, lambda *_: sys.exit(1))
    with tempfile.TemporaryDirectory() as folder:
        with tarfile.open(fileobj=io.BytesIO(git("archive", commit, "src"))) as archive:
            archive.extractall(folder, filter="data")
        header = row(("example", "method", "pairs"), "quantity")
        print(f"\n{header}{'commit':>9}{'tree':>9}{'difference (se)':>18}", flush=True)
        with ThreadPoolExecutor(arguments.jobs) as pool:
            pairs = pool.map(lambda case: compare(Path(folder, "src"), case, levels), cases)
            try:
                for group in groups:
                    report(group, list(itertools.islice(pairs, arguments.seeds)), levels)
            except BaseException:
                # without this the pool would run every remaining case first
                pool.shutdown(cancel_futures=True)
                raise


if __name__ == "__main__":
    main()
