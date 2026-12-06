"""Sphinx configuration of fabulous's documentation site (DECISIONS #41)."""

import pathlib
import runpy

from pygments.formatters import HtmlFormatter

import fabulous

HERE = pathlib.Path(__file__).parent
STATIC = HERE / "_static/brand"

# the identity's tokens and marks, written from fabulous._brand at every build
runpy.run_path(str(HERE / "_scripts/brand.py"))["main"](STATIC)
# code colors for the dark theme, scoped to it; the light theme uses pygments_style
(STATIC / "pygments-dark.css").write_text(
    HtmlFormatter(style="github-dark").get_style_defs('[data-theme="dark"] .highlight')
)

project = "fabulous"
author = "Joshua S. Speagle"
copyright = "2026, Joshua S. Speagle"
release = fabulous.__version__
version = release

extensions = [
    "myst_nb",
    "numpydoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
]
exclude_patterns = ["_build", "design", "_scripts", "README.md"]
templates_path = ["_templates"]

# MyST: $...$ math
myst_enable_extensions = ["dollarmath"]
# notebooks run at every build, and an error fails it
nb_execution_mode = "force"
nb_execution_raise_on_error = True

autosummary_generate = True
autosummary_imported_members = True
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
pygments_style = "default"


def escape_unpacking(app, what, name, obj, options, lines):
    # the docstrings write shapes as (n, *event_shape), Python's unpacking, which
    # reStructuredText would read as the start of emphasis
    lines[:] = [line.replace("*event_shape", r"\*event_shape") for line in lines]


def skip_sklearn(app, what, name, obj, skip, options):
    # NeuralQuantile is a scikit-learn estimator; scikit-learn documents the methods it adds
    return skip or (getattr(obj, "__module__", None) or "").startswith("sklearn")


def setup(app):
    app.connect("autodoc-process-docstring", escape_unpacking)
    app.connect("autodoc-skip-member", skip_sklearn)
