"""The dark image of a figure that a page's code draws in the light style (#216).

`conf.py` calls `recolor` on the finished PNG of each figure and shows the two images as one
figure, whose image follows the theme of the site.
"""

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from PIL import Image
from scipy.interpolate import RBFInterpolator

from fabulous._brand import THEMES
from fabulous.plot._colors import _diverging

BACKGROUND = {theme: np.array(to_rgb(THEMES[theme]["background"])) for theme in THEMES}


def shades(theme):
    # each color of the theme and of its coverage map, at nine opacities over the background
    ax = Figure(facecolor=BACKGROUND[theme]).add_subplot(facecolor=BACKGROUND[theme])
    coverage = _diverging(ax)(np.linspace(0, 1, 52))[:, :3]
    colors = np.vstack([[to_rgb(color) for color in THEMES[theme].values()], coverage])
    opacity = np.linspace(0, 1, 9)[:, None, None]
    return (BACKGROUND[theme] + opacity * (colors - BACKGROUND[theme])).reshape(-1, 3)


# the background and the neutral of the map repeat; the interpolation needs distinct points
LIGHT, DISTINCT = np.unique(shades("light").round(6), axis=0, return_index=True)
# from a light color to its dark counterpart, exact at the shades. The colors between them,
# where two fills overlap or an edge is smoothed, are interpolated
DARK = RBFInterpolator(LIGHT, shades("dark")[DISTINCT], kernel="linear")


def recolor(light):
    """Return the dark image of a figure's file, or None for a figure drawn on the dark one."""
    pixels = np.asarray(Image.open(light).convert("RGB"))
    corner = pixels[0, 0] / 255
    if min(THEMES, key=lambda theme: np.linalg.norm(corner - BACKGROUND[theme])) == "dark":
        return None
    colors, index = np.unique(pixels.reshape(-1, 3), axis=0, return_inverse=True)
    recolored = (255 * DARK(colors / 255).clip(0, 1)).round().astype(np.uint8)
    return Image.fromarray(recolored[index.ravel()].reshape(pixels.shape))
