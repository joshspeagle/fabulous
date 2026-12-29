"""The site's pages and the docstrings: every public name is listed, and no internal record
is cited."""

import ast
import pathlib
import re

import pytest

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
