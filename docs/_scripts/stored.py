"""The docs pages too slow to execute at every build, stored with their outputs (#175).

A stored page's source stays `<page>.md`; `refresh` executes it into `<page>.ipynb`,
which the site renders without executing, with a key of what produced the outputs: the
page, the package's sources and the versions of its dependencies. `check` lists the
pages whose key no longer matches, as warnings, or as an error with `--strict`.

    python docs/_scripts/stored.py check [--strict]
    python docs/_scripts/stored.py outdated
    python docs/_scripts/stored.py refresh [page ...]
"""

import hashlib
import pathlib
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version

DOCS = pathlib.Path(__file__).parents[1]
ROOT = DOCS.parent
# pages that take over two minutes with the default learner (implementation plan 5.5)
STORED = ["how-to/size-the-budget"]
# the distributions whose versions can change a page's outputs
DEPENDENCIES = ["numpy", "scipy", "scikit-learn", "torch", "matplotlib", "sbi", "catboost"]


def key(page):
    digest = hashlib.sha256((DOCS / f"{page}.md").read_bytes())
    for path in sorted((ROOT / "src/fabulous").rglob("*.py")):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    for name in DEPENDENCIES:
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = "absent"
        digest.update(f"{name}=={installed}".encode())
    return digest.hexdigest()


def outdated():
    import nbformat

    pages = []
    for page in STORED:
        path = DOCS / f"{page}.ipynb"
        stored = nbformat.read(path, 4).metadata.get("fabulous", {}) if path.exists() else {}
        if stored.get("key") != key(page):
            pages.append(page)
    return pages


def refresh(pages):
    import nbformat
    from myst_nb.core.read import read_myst_markdown_notebook
    from nbclient import NotebookClient

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    for page in pages:
        source = DOCS / f"{page}.md"
        notebook = read_myst_markdown_notebook(source.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            NotebookClient(
                notebook, timeout=None, resources={"metadata": {"path": folder}}
            ).execute()
        note = nbformat.v4.new_markdown_cell(
            f"```{{note}}\nThis page is stored with its outputs, computed at commit "
            f"`{commit}`, since it takes minutes to run.\n```"
        )
        notebook.cells.insert(1, note)
        notebook.metadata["fabulous"] = {"key": key(page), "commit": commit}
        nbformat.write(notebook, DOCS / f"{page}.ipynb")
        print(f"refreshed {page} at {commit}")


def main(argv):
    command, *rest = argv
    if command == "refresh":
        refresh(rest or STORED)
        return 0
    if command == "outdated":
        print(" ".join(outdated()))
        return 0
    if command == "check":
        pages = outdated()
        for page in pages:
            # a GitHub Actions annotation, shown on the run's summary
            print(f"::warning file=docs/{page}.md::stored outputs outdated; refresh them")
        return 1 if pages and "--strict" in rest else 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
