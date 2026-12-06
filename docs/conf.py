"""Sphinx configuration of fabulous's documentation site (DECISIONS #41)."""

import pathlib
import re
import runpy
from importlib.metadata import metadata

from pygments.formatters import HtmlFormatter

import fabulous

HERE = pathlib.Path(__file__).parent
STATIC = HERE / "_static/brand"

# the identity's tokens and marks, written from fabulous._brand at every build
BRAND = runpy.run_path(str(HERE / "_scripts/brand.py"))
BRAND["main"](STATIC)
# code colors for the dark theme, scoped to it; the light theme's are the theme's style
(STATIC / "pygments-dark.css").write_text(
    HtmlFormatter(style="github-dark").get_style_defs('[data-theme="dark"] .highlight')
)

project = "fabulous"
copyright = "2026, Joshua S. Speagle"
release = fabulous.__version__

extensions = [
    "myst_nb",
    "numpydoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
]
exclude_patterns = ["design"]
templates_path = ["_templates"]

# MyST: $...$ math
myst_enable_extensions = ["dollarmath"]
# notebooks run at every build, and an error fails it
nb_execution_mode = "force"
nb_execution_raise_on_error = True

autosummary_generate = True
autosummary_ignore_module_all = False
numpydoc_show_class_members = False
numpydoc_xref_param_type = True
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


def escape_markup(app, what, name, obj, options, lines):
    # outside doctests and ``literals``, which reStructuredText already reads verbatim
    for i, line in enumerate(lines):
        if not line.lstrip().startswith((">>>", "...")):
            parts = line.split("``")
            parts[::2] = [MARKUP.sub(r"\\\1", part) for part in parts[::2]]
            lines[i] = "``".join(parts)


def skip_sklearn(app, what, name, obj, skip, options):
    # NeuralQuantile is a scikit-learn estimator; scikit-learn documents the methods it adds
    return skip or (getattr(obj, "__module__", None) or "").startswith("sklearn")


def setup(app):
    # before numpydoc, which writes markup of its own
    app.connect("autodoc-process-docstring", escape_markup, priority=100)
    app.connect("autodoc-skip-member", skip_sklearn)
