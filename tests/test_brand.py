"""The identity's colors (brand.md): contrast and separation, measured as drawn."""

import io
import pathlib
import runpy
from itertools import combinations

import colorspacious
import numpy as np
import pytest
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from fabulous._brand import FILL, THEMES
from fabulous.plot import style
from fabulous.plot._colors import _diverging

# each role as a figure draws it: (color, opacity over the background); a region is a
# translucent fill, outlined by a solid line of its color
DRAWN = {
    "bayes": ("bayes", 1.0),
    "bayes region": ("bayes", FILL),
    "frequentist": ("frequentist", 1.0),
    "frequentist region": ("frequentist", FILL),
    "nominal": ("nominal", 1.0),
    "alert": ("alert", 1.0),
    "other": ("other", 1.0),
    "other region": ("other", FILL),
}
# the worst case of the palette chosen in round 1, ΔE 8.9, rounded down: a guard against a
# palette that separates worse, not a perceptual threshold (DECISIONS #37d, #40)
SEPARATION = 8.0
# WCAG 2.1's minimum contrast for text (SC 1.4.3) and for graphics (SC 1.4.11), which the
# colors that are never text meet (DECISIONS #40)
TEXT, GRAPHIC = 4.5, 3.0
NEVER_TEXT = ("alert", "other")


def _contrast(color, background):
    # WCAG 2.1: relative luminance is the CIE Y of sRGB
    pair = [to_rgb(color), to_rgb(background)]
    high, low = sorted(colorspacious.cspace_convert(pair, "sRGB1", "XYZ1")[:, 1], reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("theme", sorted(THEMES))
def test_every_solid_color_reaches_its_contrast_on_its_background(theme):
    c = THEMES[theme]
    solid = [role for role in c if role not in ("background", "code")]
    ratios = {role: _contrast(c[role], c["background"]) for role in solid}
    ratios["ink on code"] = _contrast(c["ink"], c["code"])
    short = {k: r for k, r in ratios.items() if r < (GRAPHIC if k in NEVER_TEXT else TEXT)}
    assert not short, short


DEFICIENCIES = [None, "protanomaly", "deuteranomaly", "tritanomaly"]


def _seen(theme, drawn, deficiency):
    # each (color, opacity) as shown over the background, with the deficiency simulated
    # at full severity (Machado et al. 2009)
    c = THEMES[theme]
    background = np.asarray(to_rgb(c["background"]))
    shown = {
        name: alpha * np.asarray(to_rgb(c[role])) + (1 - alpha) * background
        for name, (role, alpha) in drawn.items()
    }
    if deficiency is None:
        return shown
    space = {"name": "sRGB1+CVD", "cvd_type": deficiency, "severity": 100}
    return {
        name: np.clip(colorspacious.cspace_convert(rgb, space, "sRGB1"), 0, 1)
        for name, rgb in shown.items()
    }


def _distance(a, b):
    return float(colorspacious.deltaE(a, b, input_space="sRGB1"))


@pytest.mark.parametrize("theme", sorted(THEMES))
@pytest.mark.parametrize("deficiency", DEFICIENCIES)
def test_roles_stay_apart_with_each_color_vision_deficiency(theme, deficiency):
    # CAM02-UCS distance; roles drawn in one color, a line and its region, are not compared
    shown = _seen(theme, DRAWN, deficiency)
    distances = {
        (a, b): _distance(shown[a], shown[b])
        for a, b in combinations(DRAWN, 2)
        if DRAWN[a][0] != DRAWN[b][0]
    }
    closest = min(distances, key=distances.__getitem__)
    assert distances[closest] >= SEPARATION, (closest, distances[closest])


@pytest.mark.parametrize("theme", sorted(THEMES))
@pytest.mark.parametrize("deficiency", DEFICIENCIES)
def test_the_shades_of_nested_sets_stay_apart_from_the_other_roles(theme, deficiency):
    # the gradient of nested sets and value maps runs from the frequentist region's
    # opacity to the solid color (DECISIONS #56): sampled at eight opacities between them
    shades = {f"shade {a:.2f}": ("frequentist", a) for a in np.linspace(FILL, 1, 8)}
    others = {name: drawn for name, drawn in DRAWN.items() if drawn[0] != "frequentist"}
    shown = _seen(theme, shades | others, deficiency)
    distances = {(a, b): _distance(shown[a], shown[b]) for a in shades for b in others}
    closest = min(distances, key=distances.__getitem__)
    assert distances[closest] >= SEPARATION, (closest, distances[closest])


@pytest.mark.parametrize("theme", sorted(THEMES))
@pytest.mark.parametrize("deficiency", DEFICIENCIES)
def test_a_coverage_map_separates_under_from_over_coverage_and_both_from_nominal(theme, deficiency):
    # the map's colors at α/2 and α below and above the nominal level, and at it
    ax = Figure(facecolor=THEMES[theme]["background"]).add_subplot()
    ax.set_facecolor("none")
    shown = _diverging(ax)([0.0, 0.25, 0.5, 0.75, 1.0])[:, :3]
    if deficiency is not None:
        space = {"name": "sRGB1+CVD", "cvd_type": deficiency, "severity": 100}
        shown = np.clip(colorspacious.cspace_convert(shown, space, "sRGB1"), 0, 1)
    else:
        # whose every color is legible as a point
        colors = _diverging(ax)(np.linspace(0, 1, 101))
        assert min(_contrast(color, THEMES[theme]["background"]) for color in colors) >= GRAPHIC
    most_below, below, nominal, above, most_above = shown
    pairs = [(below, nominal), (above, nominal), (below, above), (most_below, most_above)]
    assert min(_distance(a, b) for a, b in pairs) >= SEPARATION


@pytest.mark.parametrize("theme", sorted(THEMES))
@pytest.mark.parametrize("deficiency", DEFICIENCIES)
def test_flagged_ranges_stay_apart_from_the_statistics_and_critical_value(theme, deficiency):
    drawn = {name: DRAWN[name] for name in ("bayes", "frequentist")}
    shown = _seen(theme, drawn | {"flagged": ("alert", FILL)}, deficiency)
    assert min(_distance(shown["flagged"], shown[name]) for name in drawn) >= SEPARATION


@pytest.mark.parametrize("theme", sorted(THEMES))
def test_every_color_the_plots_cycle_through_is_a_measured_role(theme):
    measured = {THEMES[theme][role].lower() for role, _ in DRAWN.values()}
    cycle = [color.lower() for color in style(theme)["axes.prop_cycle"].by_key()["color"]]
    assert set(cycle) <= measured, set(cycle) - measured


def test_the_brand_script_writes_every_color_and_draws_a_mark():
    brand = runpy.run_path(str(pathlib.Path(__file__).parents[1] / "docs/_scripts/brand.py"))
    css = brand["tokens"]()
    assert all(color in css for colors in THEMES.values() for color in colors.values())
    svg = io.BytesIO()
    brand["mark"](THEMES["dark"], svg)
    assert THEMES["dark"]["bayes"].lower() in svg.getvalue().decode().lower()
