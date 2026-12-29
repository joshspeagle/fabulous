"""The site's pages and the docstrings: every public name is listed, no internal record is
cited, and the figures keep to the identity's colors."""

import ast
import pathlib
import re

import pytest
from matplotlib.colors import is_color_like

import fabulous

ROOT = pathlib.Path(__file__).parents[1]
API = ROOT / "docs/reference/api.md"
# the repository's own records, which a reader of the site or of help() cannot follow: the
# spec and its sections, the plans, the decisions, the questions, the experiments and issues
INTERNAL = re.compile(
    r"(?i:\bthe spec\b|\bspec \d|\b(?:implementation|test)[ -]plan\b|\bdecisions? \d|"
    r"\bissues?[ /]\d)|§|DECISIONS|QUESTIONS|\b(?:[DQS]-\d+|[DQ]\d\d)\b|"
    # four digits at most, and no zero first: longer ones are colors
    r"(?<![\w&])#[1-9]\d{0,3}\b|"
    r"notes/(?:decisions|experiments|inventory|literature)|\bdocs/design\b"
)


DATA_PAGES = [
    page
    for page in [ROOT / "docs/quickstart.md", *sorted((ROOT / "docs/tutorials").glob("*.md"))]
    if page.stem != "index"
]


def internal(text):
    return [match[0] for match in INTERNAL.finditer(text)]


def test_the_api_reference_lists_every_public_name():
    listed = set(re.findall(r"^   ([\w.]+)$", API.read_text(encoding="utf-8"), flags=re.M))
    assert set(fabulous.__all__) - {"__version__"} <= listed


@pytest.mark.parametrize("page", DATA_PAGES, ids=lambda page: page.stem)
def test_the_first_code_of_a_tutorial_names_its_three_sets_of_pairs(page):
    # a set that the page does not need is named in a comment, as "no training pairs: ..."
    code = re.search(r"```\{code-cell\} python\n(.*?)```", page.read_text("utf-8"), re.DOTALL)[1]
    for name in ["train", "calibration", "test"]:
        assert re.search(rf"_{name}\b.* = |# no {name}(ing)? pairs: ", code), name


@pytest.mark.parametrize(
    "text",
    [
        "its own defaults (Spec 7.6)",
        "as the spec asks",
        "as Section §2.2 says",
        "the Implementation Plan's limit",
        "(DECISIONS #79)",
        "decision 79",
        "at 50,000 (#163)",
        "issue 163",
        "https://github.com/joshspeagle/fabulous/issues/163",
        "S-12",
        "D-25",
        "D27",
        "Q22",
        "``notes/experiments/2026-12-07-net-regularization``",
    ],
)
def test_the_search_finds_each_kind_of_internal_reference(text):
    assert internal(text)


@pytest.mark.parametrize(
    "text",
    [
        "S1 and S2 are the two sets",
        "an S0 galaxy",
        "the color #000000",
        "&#8722;",
        "a filter spec",
        "the release notes/changelog",
    ],
)
def test_the_search_passes_ordinary_text(text):
    assert not internal(text)


def test_no_page_cites_an_internal_record():
    docs = ROOT / "docs"
    pages = [page for page in docs.rglob("*.md") if page.relative_to(docs).parts[0] != "design"]
    assert pages
    found = {str(page.relative_to(docs)): internal(page.read_text("utf-8")) for page in pages}
    assert {page: cited for page, cited in found.items() if cited} == {}


def test_no_docstring_or_message_cites_an_internal_record():
    # every string of the package, so that the messages of warnings and errors count too;
    # comments are not strings
    found = []
    for path in sorted((ROOT / "src/fabulous").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                found += [(path.name, node.lineno, cited) for cited in internal(node.value)]
    assert found == []


CELL = re.compile(r"^```\{code-cell\} python\n(?:---\n.*?\n---\n|:.*?\n)*(.*?)^```", re.M | re.S)


def color_literals(code):
    # the colors and color maps that a call names, other than those of the style's cycle
    found = []
    for keyword in (node for node in ast.walk(ast.parse(code)) if isinstance(node, ast.keyword)):
        if keyword.arg == "cmap":
            found.append(ast.unparse(keyword))
        elif keyword.arg and re.search(r"color|^(?:c|[fe]c|m[fe]c)$", keyword.arg):
            strings = [n.value for n in ast.walk(keyword.value) if isinstance(n, ast.Constant)]
            found += [s for s in strings if is_color_like(s) and not re.fullmatch(r"C\d|none", s)]
    return found


def test_the_search_finds_a_color_that_the_dark_theme_does_not_have():
    assert color_literals("ax.plot(x, color='red')\nax.scatter(x, x, c='#123456', cmap='jet')")
    assert not color_literals("ax.plot(x, color='C1')\nfab.plot.sets(sets, color='bayes')")


def test_the_figures_of_the_pages_draw_in_the_colors_of_the_style():
    # the site shows each in both themes, by replacing the light colors of the style
    pages = {page.name: page.read_text("utf-8") for page in (ROOT / "docs").rglob("*.md")}
    cells = [(name, code) for name, text in pages.items() for code in CELL.findall(text)]
    assert cells
    assert [(name, found) for name, code in cells if (found := color_literals(code))] == []
