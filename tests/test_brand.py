"""The identity's colors (brand.md): contrast and separation, measured as drawn."""

import io
import pathlib
import runpy
from itertools import combinations

import colorspacious
import numpy as np
import pytest
from matplotlib.colors import to_rgb

from fabulous._brand import FILL, THEMES

# each role as a figure draws it: (color, opacity over the background); a region is a
# translucent fill, outlined by a solid line of its color
DRAWN = {
    "bayes": ("bayes", 1.0),
    "bayes region": ("bayes", FILL),
    "frequentist": ("frequentist", 1.0),
    "frequentist region": ("frequentist", FILL),
    "nominal": ("nominal", 1.0),
    "alert": ("alert", 1.0),
}
# round 1's best palette, ΔE 8.9, rounded down (DECISIONS #37d): a guard against a palette
# that separates worse, not a perceptual threshold; rose and indigo reaches 9.18 (#40)
SEPARATION = 8.0
# WCAG 2.1's minimum contrast for text (SC 1.4.3), and for graphics (SC 1.4.11): the alert
# is never text, and at 4.5:1 an orange on the light background is brown (DECISIONS #40)
TEXT, GRAPHIC = 4.5, 3.0


def _contrast(color, background):
    # WCAG 2.1: relative luminance is the CIE Y of sRGB
    pair = [to_rgb(color), to_rgb(background)]
    high, low = sorted(colorspacious.cspace_convert(pair, "sRGB1", "XYZ1")[:, 1], reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("theme", sorted(THEMES))
def test_every_solid_color_reaches_its_contrast_on_its_background(theme):
    c = THEMES[theme]
    solid = [role for role in c if role not in ("background", "code")]
    short = {
        role: ratio
        for role in solid
        if (ratio := _contrast(c[role], c["background"])) < (GRAPHIC if role == "alert" else TEXT)
    }
    if (ratio := _contrast(c["ink"], c["code"])) < TEXT:
        short["ink on code"] = ratio
    assert not short, short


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


def test_the_brand_script_writes_every_color_and_draws_a_mark():
    brand = runpy.run_path(str(pathlib.Path(__file__).parents[1] / "docs/_scripts/brand.py"))
    css = brand["tokens"]()
    assert all(color in css for colors in THEMES.values() for color in colors.values())
    svg = io.BytesIO()
    brand["mark"](THEMES["dark"], svg)
    assert THEMES["dark"]["bayes"].lower() in svg.getvalue().decode().lower()
