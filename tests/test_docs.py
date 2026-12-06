"""The site's API reference lists every public name (DECISIONS #41)."""

import pathlib
import re

import fabulous

API = pathlib.Path(__file__).parents[1] / "docs/reference/api.md"


def test_the_api_reference_lists_every_public_name():
    listed = set(re.findall(r"^   ([\w.]+)$", API.read_text(encoding="utf-8"), flags=re.M))
    assert set(fabulous.__all__) - {"__version__"} <= listed
