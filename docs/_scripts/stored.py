"""The docs pages too slow to execute at every build, stored with their outputs (#175).

A stored page's source stays `<page>.md`. `refresh` executes it and keeps its code cells
with their outputs in `_stored/<page>.ipynb`, with a key of what produced them: the
page's code, the package's tracked sources and `pyproject.toml`. At every build, `render`
writes `<page>.ipynb` from the current Markdown, unexecuted, with the stored outputs of
the code cells up to the first one whose code changed; a change to the prose alone needs
no refresh. The numbers that the text inserts are outputs too, so the strict build fails
while one of them comes from a cell without its outputs. `check` lists the pages whose key
no longer matches, as warnings, or as an error with `--strict`; `refresh` with no page
refreshes those.

    python docs/_scripts/stored.py check [--strict]
    python docs/_scripts/stored.py refresh [page ...]
"""

import hashlib
import pathlib
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version

DOCS = pathlib.Path(__file__).parents[1]
ROOT = DOCS.parent
# pages that take over two minutes with the default learner (implementation plan 5.5);
# their generated <page>.ipynb is listed in .gitignore
STORED = ["how-to/size-the-budget"]
# recorded with the outputs, not keyed: unpinned, they change with every upstream release
VERSIONS = ["numpy", "scipy", "scikit-learn", "torch", "matplotlib", "sbi"]


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout


def notebook(page):
    from myst_nb.core.read import read_myst_markdown_notebook

    return read_myst_markdown_notebook((DOCS / f"{page}.md").read_text(encoding="utf-8"))


def code(cells):
    return [cell for cell in cells if cell.cell_type == "code"]


def key(page):
    digest = hashlib.sha256()
    for cell in code(notebook(page).cells):
        digest.update(cell.source.encode() + b"\0")
    for path in ["pyproject.toml", *git("ls-files", "src/fabulous").split()]:
        digest.update(path.encode() + b"\0" + (ROOT / path).read_bytes())
    return digest.hexdigest()


def stored(page):
    import nbformat

    path = DOCS / "_stored" / f"{page}.ipynb"
    return nbformat.read(path, 4) if path.exists() else None


def outdated():
    current = []
    for page in STORED:
        kept = stored(page)
        if kept is None or kept.metadata.get("fabulous", {}).get("key") != key(page):
            current.append(page)
    return current


def installed(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def refresh(pages):
    import nbclient
    import nbformat

    commit = git("rev-parse", "--short", "HEAD").strip()
    versions = {"python": platform.python_version()}
    versions |= {name: installed(name) for name in VERSIONS if installed(name)}
    for page in pages:
        executed, page_key = notebook(page), key(page)
        with tempfile.TemporaryDirectory() as folder:
            nbclient.execute(executed, cwd=folder, timeout=None, record_timing=False)
        executed.cells = code(executed.cells)
        executed.metadata["fabulous"] = {"key": page_key, "commit": commit, "versions": versions}
        path = DOCS / "_stored" / f"{page}.ipynb"
        path.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(executed, path)
        print(f"refreshed {page} at {commit}")


def render(page):
    import nbformat

    current, kept = notebook(page), stored(page)
    # executed by refresh, never by the build; Python's lexer for its cells
    current.metadata["mystnb"] = {"execution_mode": "off"}
    current.metadata["kernelspec"]["language"] = "python"
    previous = code(kept.cells) if kept is not None else []
    # outputs in order up to the first changed cell, since later cells may depend on it
    for cell, old in zip(code(current.cells), previous, strict=False):
        if cell.source != old.source:
            break
        cell.outputs = old.outputs
    if kept is not None:
        commit = kept.metadata.get("fabulous", {}).get("commit", "unknown")
        note = f"This page is stored with its outputs, computed at commit `{commit}`."
        if page in outdated():
            note += (
                " The code has changed since, and the cells from the first changed one show"
                " no output until the page is refreshed."
            )
        current.cells.insert(1, nbformat.v4.new_markdown_cell(f"```{{note}}\n{note}\n```"))
    path = DOCS / f"{page}.ipynb"
    text = nbformat.writes(current)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def main(argv):
    command, *rest = argv or [""]
    if command == "refresh":
        refresh(rest or outdated())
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
