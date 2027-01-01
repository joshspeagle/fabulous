"""The site's pages and the docstrings: every public name, calibration method and warning is
documented and shown, no internal record is cited, and the figures keep to the identity's
colors."""

import ast
import importlib
import inspect
import itertools
import pathlib
import re

import pytest
from matplotlib.colors import is_color_like

import fabulous
from fabulous.calibration._settings import METHODS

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


def public_objects():
    # the names of the package and of its public modules, with the methods of its classes. The
    # two interfaces that a user's model implements have their example on the class
    for name in ["", ".adapters", ".calibration.backends", ".examples", ".plot"]:
        module = importlib.import_module(f"fabulous{name}")
        for each in (getattr(module, public) for public in module.__all__):
            if inspect.isroutine(each) or inspect.isclass(each):
                yield f"{each.__module__}.{each.__qualname__}", each
            if not name and inspect.isclass(each) and "Model" not in each.__name__:
                for method, function in inspect.getmembers(each, is_ours):
                    if method[0] != "_":
                        yield function.__qualname__, function


def is_ours(member):
    # a method of this package, not one that a class inherits from another
    python = inspect.isfunction(member) or inspect.ismethod(member)
    return python and member.__module__.startswith("fabulous")


def test_every_public_name_has_an_example():
    objects = dict(public_objects())
    assert {"Calibrator.fit", "fabulous.plot._sets.compare"} <= set(objects)
    assert [name for name, each in objects.items() if ">>>" not in (each.__doc__ or "")] == []


def names_in(code):
    # the strings and the attributes that Python code names
    nodes = list(ast.walk(ast.parse(code)))
    strings = {node.value for node in nodes if isinstance(node, ast.Constant)}
    return strings | {node.attr for node in nodes if isinstance(node, ast.Attribute)}


def test_every_calibration_method_is_explained_and_shown():
    text = (ROOT / "docs/concepts/calibration.md").read_text("utf-8")
    assert set(re.findall(r'^\| `"(\w+)"` \|', text, flags=re.M)) == set(METHODS)
    guide = (ROOT / "docs/how-to/choose-a-calibrator.md").read_text("utf-8")
    assert set(METHODS) - names_in("\n".join(CELL.findall(guide))) == set()


def test_every_calibration_method_and_statistic_has_a_test_of_its_coverage():
    methods = names_in((ROOT / "tests/test_calibration_coverage.py").read_text("utf-8"))
    assert set(METHODS) - methods == set()
    kinds = {name: getattr(getattr(fabulous, name), "__mro__", ()) for name in fabulous.__all__}
    statistics = {name for name, bases in kinds.items() if fabulous.Statistic in bases[1:]}
    assert "Waldo" in statistics
    assert statistics - names_in((ROOT / "tests/test_coverage.py").read_text("utf-8")) == set()


def message_forms(node, options):
    # the forms of a message, with … for each value that it inserts. options holds the literal
    # strings that a loop gives a name
    if isinstance(node, ast.Constant):
        return {str(node.value)}
    if isinstance(node, ast.JoinedStr):
        parts = (message_forms(part, options) for part in node.values)
        return {"".join(form) for form in itertools.product(*parts)}
    value = node.value if isinstance(node, ast.FormattedValue) else node
    return options.get(ast.unparse(value), {"…"})


def warnings_of(code):
    # the class and the form of each message that the code warns with, from the one form of the
    # call that this search reads
    write = "write warn(message, Category), with warn of fabulous._warnings"
    nodes, options = list(ast.walk(ast.parse(code))), {}
    for loop in (node for node in nodes if isinstance(node, ast.For)):
        rows = getattr(loop.iter, "elts", [None])
        if all(isinstance(each, ast.Tuple) for each in [loop.target, *rows]):
            for name, *given in zip(loop.target.elts, *(row.elts for row in rows), strict=True):
                options[ast.unparse(name)] = {
                    form for each in given for form in message_forms(each, {})
                }
    for node in nodes:
        if isinstance(node, ast.Import | ast.ImportFrom) and "warnings" in {
            getattr(node, "module", None),
            *(each.name for each in node.names),
        }:
            raise ValueError(f"{write}; got {ast.unparse(node)}")
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "warn":
            if len(node.args) != 2:
                raise ValueError(f"{write}; got {ast.unparse(node)}")
            message, category = node.args
            yield from ((ast.unparse(category), form) for form in message_forms(message, options))
        elif isinstance(node, ast.Call) and ast.unparse(node.func) == "_warn":
            # the diagnostics' own function, which warns with the message it is given
            yield from (("DiagnosticWarning", form) for form in message_forms(*node.args, options))


def test_the_search_finds_each_form_of_a_warning():
    code = """
for count, text in ((a, "touch the edge"), (b, f"span {c} cells")):
    warn(f"{count} sets {text}", GridWarning)
_warn("few pairs")
for name, state in (first, second):
    warn(f"{name} is {state}", GridWarning)
"""
    assert set(warnings_of(code)) == {
        ("GridWarning", "… sets touch the edge"),
        ("GridWarning", "… sets span … cells"),
        ("DiagnosticWarning", "few pairs"),
        ("GridWarning", "… is …"),
    }


@pytest.mark.parametrize(
    "code",
    [
        "import warnings",
        "from warnings import catch_warnings",
        'warn("few pairs", category=GridWarning)',
    ],
)
def test_the_search_refuses_a_warning_that_it_cannot_read(code):
    with pytest.raises(ValueError, match=r"write warn\(message, Category"):
        list(warnings_of(code))


def test_the_page_of_warnings_explains_each_message():
    text = (ROOT / "docs/reference/warnings.md").read_text("utf-8")
    sections = re.findall(r"^## `(\w+)`\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
    explained = {(name, quote) for name, body in sections for quote in quotes(body)}
    given = set()
    for path in (ROOT / "src/fabulous").rglob("*.py"):
        if path.name != "_warnings.py":  # which holds `warn`, and no message
            given |= set(warnings_of(path.read_text("utf-8")))
    assert given - {("DiagnosticWarning", "…")} == explained
    assert {name for name, _ in sections} == set(fabulous.warnings.__all__) - {"FabulousWarning"}
    for entry in (each for _, body in sections for each in body.split("\n> ")[1:]):
        for label in ("When", "What it means", "What to do"):
            assert re.search(rf"^\*\*{label}\.\*\* \S", entry, flags=re.M), (label, entry)


def quotes(body):
    return re.findall(r"^> (.+)$", body, flags=re.M)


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
