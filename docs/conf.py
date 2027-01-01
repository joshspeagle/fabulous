"""Sphinx configuration of fabulous's documentation site (DECISIONS #41)."""

import html
import os
import pathlib
import re
import runpy
import unicodedata
from importlib.metadata import metadata
from typing import ClassVar

from docutils import nodes
from docutils.parsers.rst import directives
from pygments.formatters import HtmlFormatter
from sphinx.transforms import SphinxTransform
from sphinx.util.docutils import SphinxDirective

import fabulous
from fabulous._brand import THEMES

HERE = pathlib.Path(__file__).parent
STATIC = HERE / "_static/brand"

# the identity's tokens and marks, written from fabulous._brand at every build
BRAND = runpy.run_path(str(HERE / "_scripts/brand.py"))
BRAND["main"](STATIC)
# the Concepts pages' figures, drawn from the package as it is at every build
FIGURES = runpy.run_path(str(HERE / "_scripts/figures.py"))
FIGURES["main"](HERE / "_figures")
# the dark images of the figures that the pages' code draws
RECOLOR = runpy.run_path(str(HERE / "_scripts/dark.py"))["recolor"]
# where the site is deployed
SITE = runpy.run_path(str(HERE / "_scripts/versions.py"))["SITE"]
# code colors for the dark theme, scoped to it; the light theme's are the theme's style
(STATIC / "pygments-dark.css").write_text(
    HtmlFormatter(style="github-dark").get_style_defs('[data-theme="dark"] .highlight')
)

project = "fabulous"
# the notice of the license the package ships under, so that the site cannot contradict it
copyright = re.search(r"Copyright \(c\) (.+)", (HERE.parent / "LICENSE.txt").read_text())[1]
release = fabulous.__version__

extensions = [
    "myst_nb",
    "numpydoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
]
# the pages stored with their outputs render from <page>.ipynb, written here from the
# Markdown and the stored outputs, unexecuted; the Markdown is kept out (#175)
STORED = runpy.run_path(str(HERE / "_scripts/stored.py"))
for page in STORED["STORED"]:
    STORED["render"](page)
exclude_patterns = ["design", "_stored", *(f"{page}.md" for page in STORED["STORED"])]
templates_path = ["_templates"]

# MyST: $...$ math
myst_enable_extensions = ["colon_fence", "dollarmath"]
# notebooks run at every build, and an error fails it
nb_execution_mode = "force"
nb_execution_raise_on_error = True
# a temporary folder, so files a page writes, such as sbi's logs, stay out of the sources
nb_execution_in_temp = True
# a whole tutorial is meant to run in under two minutes (implementation plan 5.5), so
# no cell needs more; the default of 30 s failed a cell on a loaded machine
nb_execution_timeout = 120
# the lines that a cell prints are one output, whatever parts the kernel sends them in
nb_merge_streams = True
# figures of twice the resolution at which a page shows them, sharp on a phone's screen
os.environ["MATPLOTLIBRC"] = str(HERE / "matplotlibrc")

autosummary_generate = True
autosummary_ignore_module_all = False
numpydoc_show_class_members = False
numpydoc_xref_param_type = True
# parameter types link the package's classes and matplotlib's Axes; their other words,
# such as shapes, name no object
numpydoc_xref_ignore = "all"
CLASSES = [name for name in fabulous.__all__ if isinstance(getattr(fabulous, name), type)]
numpydoc_xref_aliases = {name: f"fabulous.{name}" for name in CLASSES}
numpydoc_xref_aliases["Axes"] = "matplotlib.axes.Axes"
toc_object_entries_show_parents = "hide"
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
}

html_theme = "fabulous"
html_theme_path = ["_themes"]
html_title = "fabulous"
html_static_path = ["_static"]
html_favicon = "_static/brand/mark-light.svg"
html_copy_source = False
html_context = {
    "font_url": BRAND["FONT_URL"],
    "underline": BRAND["underline"](),
    "license": metadata("fabulous-sbi")["License-Expression"],
}


# a * or | that would open emphasis or a substitution in reStructuredText; the docstrings
# use neither, and write shapes as (n, *event_shape) and volumes as |R(X)|
MARKUP = re.compile(r"(?<![\w\\`*])([*|])(?=[^\s*|])")
# inline literals and roles, such as :math:`...`, whose text is not markup
VERBATIM = re.compile(r"(``.*?``|`[^`]*`)")


def escape_markup(app, what, name, obj, options, lines):
    # prose only: a literal block or directive (after a line ending in ::, while indented
    # past it), a doctest with its output (to the next blank line) and inline literals are
    # read verbatim, where a backslash would show
    block, doctest = None, False
    for i, line in enumerate(lines):
        indent = len(line) - len(line.lstrip())
        if block is not None and (not line.strip() or indent > block):
            continue
        block = None
        doctest = bool(line.strip()) and (doctest or line.lstrip().startswith(">>>"))
        if line.rstrip().endswith("::"):
            block = indent
        if not doctest:
            parts = VERBATIM.split(line)
            parts[::2] = [MARKUP.sub(r"\\\1", part) for part in parts[::2]]
            lines[i] = "".join(parts)


def skip_sklearn(app, what, name, obj, skip, options):
    # NeuralQuantile is a scikit-learn estimator; scikit-learn documents the methods it adds
    return skip or (getattr(obj, "__module__", None) or "").startswith("sklearn")


# ```{fab-figure} name, with :alt: and a one-paragraph caption: a figure of figures.py
# in each theme, the hidden theme's image never loaded
class Figure(SphinxDirective):
    required_arguments = 1
    option_spec: ClassVar = {"alt": directives.unchanged_required}
    has_content = True

    def run(self):
        name = self.arguments[0]
        if name not in FIGURES["FIGURES"]:
            raise self.error(f"no figure {name!r} in docs/_scripts/figures.py")
        if "alt" not in self.options:
            raise self.error(f"fab-figure {name!r} needs an :alt: text")
        caption = self.parse_content_to_nodes()
        if len(caption) != 1 or not isinstance(caption[0], nodes.paragraph):
            raise self.error(f"fab-figure {name!r} needs a caption of one paragraph")
        figure = nodes.figure()
        self.set_source_info(figure)
        for theme in THEMES:
            figure += nodes.image(
                uri=f"/_figures/{name}-{theme}.svg",
                alt=self.options["alt"],
                classes=[f"only-{theme}"],
                loading="lazy",
            )
        figure += nodes.caption(caption[0].rawsource, "", *caption[0].children)
        return [figure]


# MathJax sets the hat of a Greek letter, which a web font, split into files by script, places
# beside the letter, and the subscripts that docstrings write as in ĉ_α
SYMBOL = re.compile("((?<!\\w)[^\\W\\d_]\u0302?_[\u03b1-\u03c9]|[\u0391-\u03c9]\u0302)")


def tex(symbol):
    return re.sub("(.)\u0302", r"\\hat{\1}", unicodedata.normalize("NFD", symbol))


class Symbols(SphinxTransform):
    default_priority = 400

    def apply(self):
        # not in a title, whose text the browser's tab and the search show too
        verbatim = (nodes.literal, nodes.math, nodes.FixedTextElement, nodes.title)
        for text in list(self.document.findall(nodes.Text)):
            if isinstance(text.parent, verbatim) or not SYMBOL.search(text):
                continue
            parts = SYMBOL.split(text)
            parts[::2] = [nodes.Text(part) for part in parts[::2]]
            parts[1::2] = [nodes.math("", tex(symbol)) for symbol in parts[1::2]]
            text.parent.replace(text, [part for part in parts if part.astext()])


# beside the image of a figure that a page's code draws, which MyST-NB writes to its output
# folder, the dark one, under the same caption and the hidden theme's image never loaded
def follow_theme(app, doctree):
    for image in list(doctree.findall(nodes.image)):
        light = pathlib.Path(app.env.relfn2path(image["uri"])[1])
        if light.parent.name != "jupyter_execute" or (recolored := RECOLOR(light)) is None:
            continue
        dark = image.deepcopy()
        dark["uri"] = image["uri"].replace(light.stem, f"{light.stem}-dark")
        recolored.save(light.with_stem(f"{light.stem}-dark"))
        for each, theme in (image, "light"), (dark, "dark"):
            each["classes"] = [*each["classes"], f"only-{theme}"]
            each["loading"] = "lazy"
        image.parent.insert(image.parent.index(image) + 1, dark)


# the text of an output
OUTPUT = re.compile(r'(<div class="output [^"]*"><div class="highlight"><pre>)(.*?)</pre>', re.S)
# where a cell's warning was raised, a temporary file of the build
CELL = re.compile(r"[^\s<>]*/ipykernel_\d+/\d+\.py:\d+: ")
# the characters of fabulous.css's code font that an output holds in a 1280 px window
FITS = 78


def wrap_output(app, pagename, templatename, context, doctree):
    # leaves out the paths of cells, and marks the lines that no window shows whole, such as
    # a warning, for fabulous.css to wrap. The shorter ones scroll on a phone, so that the
    # rows of a table and of an array stay aligned. Pygments closes its spans at the end of
    # each line
    def lines(match):
        marked = [
            f'<span class="fab-wrap">{line}</span>'
            if len(html.unescape(re.sub(r"<[^>]+>", "", line))) > FITS
            else line
            for line in CELL.sub("", match[2]).split("\n")
        ]
        return match[1] + "\n".join(marked) + "</pre>"

    if "body" in context:
        # autosummary joins the parameters of a signature by spaces that do not break
        body = context["body"].replace(",\N{NO-BREAK SPACE}", ", ")
        body = body.replace("</code></a>(", "</code></a><wbr>(")
        context["body"] = OUTPUT.sub(lines, body)


# the description of a page is in its front matter, for search engines and llms.txt; that of a
# generated page of the reference is the first line of the docstring. The Open Graph tags make
# the preview of a link
def describe(app, doctree):
    tags = [tag for tag in doctree.findall(nodes.meta) if tag.get("name") == "description"]
    if not tags:
        # with the letters whose hats the class Symbols turned into math
        first = " ".join(next(doctree.findall(nodes.paragraph)).astext().split())
        first = re.sub(r"\\hat\{(.)\}", "\\1\u0302", first)
        tags = [nodes.meta(name="description", content=first)]
        doctree.append(tags[0])
    description = tags[0]["content"]
    app.env.metadata[app.env.docname]["description"] = description
    preview = {"type": "website", "title": next(doctree.findall(nodes.title)).astext()}
    for name, content in (preview | {"description": description}).items():
        doctree.append(nodes.meta(property=f"og:{name}", content=content))


# llms.txt, a list of the pages for language models (https://llmstxt.org), in the order of the
# menu. The addresses are those of a release, and docs/_scripts/versions.py changes them for main
def list_pages(app, exception):
    if exception or app.builder.name != "html":
        return

    def below(page):
        yield page
        for child in app.env.toctree_includes.get(page, []):
            yield from below(child)

    lines = [f"# {project} {release}", "", f"> {metadata('fabulous-sbi')['Summary']}"]
    for section in app.env.toctree_includes[app.config.root_doc]:
        lines += ["", f"## {app.env.titles[section].astext()}", ""]
        for page in below(section):
            title, address = app.env.titles[page].astext(), f"{SITE}{page}.html"
            lines.append(f"- [{title}]({address}): {app.env.metadata[page]['description']}")
    (app.outdir / "llms.txt").write_text("\n".join(lines) + "\n", "utf-8")


def setup(app):
    # before Sphinx collects the images, at priority 500
    app.connect("doctree-read", follow_theme, priority=400)
    app.connect("doctree-read", describe)
    app.add_directive("fab-figure", Figure)
    app.add_transform(Symbols)
    # before numpydoc, which writes markup of its own
    app.connect("autodoc-process-docstring", escape_markup, priority=100)
    app.connect("autodoc-skip-member", skip_sklearn)
    app.connect("html-page-context", wrap_output)
    app.connect("build-finished", list_pages)
