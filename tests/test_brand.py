"""The identity's colors (brand.md): contrast and separation, measured as drawn."""

import importlib.util
import pathlib
from itertools import combinations

import colorspacious
import numpy as np
import pytest
from matplotlib.colors import to_rgb

from fabulous._brand import FILL, THEMES

SOLID = ["ink", "muted", "nominal", "bayes", "frequentist", "alert"]
# each role as a figure draws it: (color, opacity over the background); a region and the
# nominal band are translucent fills, outlined by a solid line of their color
DRAWN = {
    "bayes": ("bayes", 1.0),
    "bayes region": ("bayes", FILL),
    "frequentist": ("frequentist", 1.0),
    "frequentist region": ("frequentist", FILL),
    "nominal": ("nominal", 1.0),
    "nominal band": ("nominal", FILL / 2),
    "alert": ("alert", 1.0),
}
# the chosen palette's worst case on the identity board is ΔE 8.9 (Bayes region against
# the nominal band, tritanopia, dark theme); a change that brings two roles closer than
# this, rounded down, makes them harder to tell apart than what was chosen (DECISIONS #37)
SEPARATION = 8.0


def _luminance(color):
    # WCAG 2.1 relative luminance: linearized sRGB, weighted
    rgb = np.asarray(to_rgb(color))
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return linear @ [0.2126, 0.7152, 0.0722]


def _contrast(color, background):
    high, low = sorted([_luminance(color), _luminance(background)], reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("theme", sorted(THEMES))
def test_every_solid_color_reaches_text_contrast_on_its_background(theme):
    # 4.5:1 is WCAG 2.1's minimum for text (SC 1.4.3); each solid color can also be text
    c = THEMES[theme]
    low = {role: _contrast(c[role], c["background"]) for role in SOLID}
    low["ink on code"] = _contrast(c["ink"], c["code"])
    assert min(low.values()) >= 4.5, low


@pytest.mark.parametrize("theme", sorted(THEMES))
@pytest.mark.parametrize("deficiency", [None, "protanomaly", "deuteranomaly", "tritanomaly"])
def test_roles_stay_apart_with_each_color_vision_deficiency(theme, deficiency):
    # CAM02-UCS distance, with the deficiency simulated at full severity (Machado et al.
    # 2009); roles drawn in one color, a line and its region, are not compared
    c = THEMES[theme]
    background = np.asarray(to_rgb(c["background"]))
    shown = {
        name: alpha * np.asarray(to_rgb(c[role])) + (1 - alpha) * background
        for name, (role, alpha) in DRAWN.items()
    }
    if deficiency is not None:
        space = {"name": "sRGB1+CVD", "cvd_type": deficiency, "severity": 100}
        shown = {
            name: np.clip(colorspacious.cspace_convert(rgb, space, "sRGB1"), 0, 1)
            for name, rgb in shown.items()
        }
    distances = {
        (a, b): float(colorspacious.deltaE(shown[a], shown[b], input_space="sRGB1"))
        for a, b in combinations(DRAWN, 2)
        if DRAWN[a][0] != DRAWN[b][0]
    }
    closest = min(distances, key=distances.__getitem__)
    assert distances[closest] >= SEPARATION, (closest, distances[closest])


def test_the_brand_script_writes_every_color_and_a_mark_per_theme(tmp_path):
    path = pathlib.Path(__file__).parents[1] / "docs" / "_scripts" / "brand.py"
    spec = importlib.util.spec_from_file_location("brand", path)
    brand = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(brand)
    brand.main(tmp_path)
    css = (tmp_path / "tokens.css").read_text()
    assert all(color in css for colors in THEMES.values() for color in colors.values())
    assert {path.name for path in tmp_path.glob("*.svg")} == {"mark-dark.svg", "mark-light.svg"}
