"""The docs pages too slow to execute at every build, stored with their outputs (#175).

A stored page's source stays `<page>.md`. `refresh` executes it and keeps its outputs in
`_stored/<page>.ipynb`, with a key of what produced them: the page's code cells, the
package's sources and the versions of its dependencies. At every build, `render` writes
`<page>.ipynb` from the current Markdown, with each code cell's stored outputs if its code
is unchanged, and the site renders it without executing it; a change to the prose alone
needs no refresh. `check` lists the pages whose key no longer matches, as warnings, or as
an error with `--strict`.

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


def notebook(page):
    from myst_nb.core.read import read_myst_markdown_notebook

    return read_myst_markdown_notebook((DOCS / f"{page}.md").read_text(encoding="utf-8"))


def key(page):
    digest = hashlib.sha256()
    for cell in notebook(page).cells:
        if cell.cell_type == "code":
            digest.update(cell.source.encode())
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


def stored(page):
    import nbformat

    path = DOCS / "_stored" / f"{page}.ipynb"
    return nbformat.read(path, 4) if path.exists() else None


def outdated():
    pages = []
    for page in STORED:
        kept = stored(page)
        if kept is None or kept.metadata.get("fabulous", {}).get("key") != key(page):
            pages.append(page)
    return pages


def refresh(pages):
    import nbformat
    from nbclient import NotebookClient

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    for page in pages:
        executed = notebook(page)
        with tempfile.TemporaryDirectory() as folder:
            client = NotebookClient(
                executed, timeout=None, resources={"metadata": {"path": folder}}
            )
            client.execute()
        executed.metadata["fabulous"] = {"key": key(page), "commit": commit}
        path = DOCS / "_stored" / f"{page}.ipynb"
        path.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(executed, path)
        print(f"refreshed {page} at {commit}")


def render(page):
    import nbformat

    current, kept = notebook(page), stored(page)
    outputs = {}
    if kept is not None:
        outputs = {cell.source: cell.outputs for cell in kept.cells if cell.cell_type == "code"}
        commit = kept.metadata["fabulous"]["commit"]
        note = (
            f"This page is stored with its outputs, computed at commit `{commit}`, "
            "since it takes minutes to run."
        )
        current.cells.insert(1, nbformat.v4.new_markdown_cell(f"```{{note}}\n{note}\n```"))
    for cell in current.cells:
        if cell.cell_type == "code":
            cell.outputs = outputs.get(cell.source, [])
    nbformat.write(current, DOCS / f"{page}.ipynb")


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
