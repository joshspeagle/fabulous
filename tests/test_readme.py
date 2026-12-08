"""The README's examples run as written and print what it shows (the quickstart of the
vision, milestone 3.8)."""

import pathlib
import re

import pytest

TEXT = (pathlib.Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
# each example, with the output shown in the text block after it, before the next example
EXAMPLES = re.findall(r"```python\n(.*?)```(?:[^`]*?```text\n(.*?)```)?", TEXT, flags=re.DOTALL)


def test_the_readme_has_a_python_example():
    assert EXAMPLES


def test_every_output_the_readme_shows_follows_an_example():
    assert TEXT.count("```text\n") == sum(bool(output) for _, output in EXAMPLES)


NUMBER = r"-?\d+(?:\.\d+)?"


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(("code", "output"), EXAMPLES)
def test_the_readme_examples_print_what_it_shows(code, output, capsys):
    exec(code, {})
    if output:
        printed = capsys.readouterr().out
        assert re.sub(NUMBER, "#", printed) == re.sub(NUMBER, "#", output)
        # the fits behind the numbers differ in their last digits across platforms and
        # library versions (DECISIONS #89); 0.01 is the Monte Carlo standard error of a
        # coverage estimated from 1,000 held-out pairs, √(0.9 · 0.1 / 1000) ≈ 0.0095, so a
        # difference below it does not change what the reader learns
        shown = [float(value) for value in re.findall(NUMBER, output)]
        assert [float(value) for value in re.findall(NUMBER, printed)] == pytest.approx(
            shown, abs=0.01
        )
