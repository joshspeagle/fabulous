"""Write the identity's CSS tokens and marks, from the colors of fabulous._brand.

Run: python docs/_scripts/brand.py [OUT], by default into docs/_static/brand. It writes
tokens.css, the colors and fonts as CSS custom properties for the light theme and the
dark one, and the mark (f + b: the f drawn as interval bars, the b's bowl as a density)
for each theme, as mark-light.svg and mark-dark.svg.
"""

import pathlib
import sys

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure

from fabulous._brand import FILL, THEMES

# the type pairing (brand.md §6), as CSS font stacks
FONTS = {"font-text": '"Source Sans 3", sans-serif', "font-code": '"JetBrains Mono", monospace'}
# their styles that the site draws (Google Fonts axes): text in regular, italic, semibold
# and bold; code in regular and bold, which the syntax colors use
FONT_URL = (
    "https://fonts.googleapis.com/css2?family=Source+Sans+3:ital,wght@0,400;0,600;0,700;1,400"
    "&family=JetBrains+Mono:wght@400;700&display=swap"
)

# the stroke of the mark, as a fraction of its side
STROKE = 0.028


def tokens():
    def block(selector, entries):
        lines = [f"  --fab-{name}: {value};" for name, value in entries.items()]
        return "\n".join([f"{selector} {{", *lines, "}"])

    light = block(":root", THEMES["light"] | FONTS | {"fill": FILL})
    dark = block('[data-theme="dark"]', THEMES["dark"])
    return f"{light}\n\n{dark}\n"


# the mark's geometry is that of mark B on the identity board
# (notes/experiments/2026-12-06-identity-board/board.py), which stays a frozen record


def capped(ax, start, end, cap, color, width):
    # an interval bar: a segment with a perpendicular cap at each end
    (x0, y0), (x1, y1) = start, end
    length = np.hypot(x1 - x0, y1 - y0)
    nx, ny = (y0 - y1) / length * cap, (x1 - x0) / length * cap
    ax.plot([x0, x1], [y0, y1], color=color, lw=width, solid_capstyle="butt")
    for x, y in (start, end):
        ax.plot([x - nx, x + nx], [y - ny, y + ny], color=color, lw=width)


def mark(colors, path):
    fig = Figure(figsize=(1, 1))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    width = STROKE * 72
    capped(ax, (0.38, 0.1), (0.38, 0.9), 0.07, colors["frequentist"], width)
    capped(ax, (0.18, 0.66), (0.62, 0.66), 0.07, colors["frequentist"], width)
    y = np.linspace(0.1, 0.56, 200)
    bowl = 0.38 + 0.44 * np.exp(-0.5 * ((y - 0.31) / 0.085) ** 2)
    ax.fill_betweenx(y, 0.38, bowl, color=colors["bayes"], alpha=FILL, lw=0)
    ax.plot(bowl, y, color=colors["bayes"], lw=width)
    # no date and fixed element ids, so that a rerun writes the same bytes
    with rc_context({"svg.hashsalt": "fabulous"}):
        fig.savefig(path, format="svg", transparent=True, metadata={"Date": None})


def underline():
    # word mark W3's figure under the name, in a 100 by 16 box: a posterior density
    # (center 55, scale 12, peak 7 above the baseline at 10), as SVG path data, and the
    # capped interval beneath it, its center ± 22 (notes/experiments/2026-12-06-identity-board-2)
    x = np.linspace(0, 100, 41)
    y = 10 - 7 * np.exp(-0.5 * ((x - 55) / 12) ** 2)
    curve = "M" + " L".join(f"{a:.1f} {b:.2f}" for a, b in zip(x, y, strict=True))
    return {"curve": curve, "interval": "M33 14 H77 M33 12 V16 M77 12 V16"}


def main(out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokens.css").write_text(tokens())
    for theme, colors in THEMES.items():
        mark(colors, out / f"mark-{theme}.svg")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parents[1] / "_static/brand")
