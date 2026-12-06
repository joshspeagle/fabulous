"""The README's examples run as written (the quickstart of the vision, milestone 3.8)."""

import pathlib
import re

import pytest

README = pathlib.Path(__file__).parents[1] / "README.md"
EXAMPLES = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.DOTALL)


def test_the_readme_has_a_python_example():
    assert EXAMPLES


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("code", EXAMPLES)
def test_the_readme_examples_run_without_warnings(code):
    exec(code, {})
