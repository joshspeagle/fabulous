"""The README's examples run as written and print what it shows (the quickstart of the
vision, milestone 3.8)."""

import contextlib
import io
import pathlib
import re

import pytest

README = pathlib.Path(__file__).parents[1] / "README.md"
# each example, with the output shown in a text block right after it, if any
EXAMPLES = re.findall(
    r"```python\n(.*?)```(?:\n\n[^`]*?\n\n```text\n(.*?)```)?",
    README.read_text(encoding="utf-8"),
    flags=re.DOTALL,
)


def test_the_readme_has_a_python_example():
    assert EXAMPLES


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(("code", "output"), EXAMPLES)
def test_the_readme_examples_print_what_it_shows(code, output):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(code, {})
    if output:
        assert printed.getvalue() == output
