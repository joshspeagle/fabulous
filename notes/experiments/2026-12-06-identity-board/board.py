"""The identity board of milestone 5.1: the options of docs/design/brand.md, rendered.

Question: which mark, palette and type pairing should fabulous use? Josh picks
(DECISIONS #13); this script renders the options and measures what can be measured.

Design. Three pages and one table, written to OUT_DIR:

* marks.png: the four mark directions of brand.md §3, rasterized at 16, 64 and 256 px
  and shown at one size, in the light and dark themes, beside the word mark, in the
  first palette;
* palettes.png: three palettes of the two semantic colors (Bayes, frequentist) and the
  alert (under-coverage), with the themes' nominal color (the nominal level), each in
  both themes with a sample figure drawn in a matplotlib style made from the palette;
* type.png: four pairings of a humanist sans for text with a monospace for code, and
  the tagline candidates of brand.md §1;
* measurements.md: what is measured below, for every palette, theme and font.

Measurements, of the colors as a figure draws them (DRAWN): a region or band is a
translucent fill over the background, always outlined by a line of its solid color;
every other figure mark is solid. The marks are logos, which WCAG exempts, and are not
measured.

* Contrast against the theme's background, by the WCAG 2.1 formula. WCAG 2.1 asks 3:1
  of graphical objects (SC 1.4.11) and 4.5:1 of text (SC 1.4.3). A fill need not reach
  3:1, since its solid outline carries it; its contrast is reported.
* Separation: the smallest CAM02-UCS distance between drawn colors of different roles
  (ΔE ≈ 1 is about one just-noticeable difference), and the pair that reaches it, with
  normal vision and with protanopia, deuteranopia and tritanopia simulated at full
  severity (Machado et al. 2009, as implemented by colorspacious). No pass mark is set:
  the distances compare the palettes, and 5.2 sets the check of the chosen one.
* Glyphs: which characters of NOTATION each font lacks.

Run: python board.py OUT_DIR. The fonts are fetched from Google Fonts into
OUT_DIR/fonts on the first run. Needs matplotlib and colorspacious.
"""

import pathlib
import re
import sys
import unicodedata
import urllib.request
from itertools import combinations

import colorspacious
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, Polygon

THEMES = {
    "light": {
        "background": "#FBFAF7",
        "ink": "#1C1E24",
        "muted": "#5B606B",
        "code": "#EFECE4",
        "nominal": "#3D424C",
    },
    "dark": {
        "background": "#15171C",
        "ink": "#ECEAE4",
        "muted": "#A3A8B3",
        "code": "#23262D",
        "nominal": "#C9CDD4",
    },
}
PALETTES = {
    "indigo and amber": {
        "light": {"bayes": "#4B48C6", "frequentist": "#A85800", "alert": "#8C1C13"},
        "dark": {"bayes": "#A3A1FF", "frequentist": "#F5A742", "alert": "#FF5C9A"},
    },
    "plum and teal": {
        "light": {"bayes": "#8A3A8C", "frequentist": "#00776A", "alert": "#C94A00"},
        "dark": {"bayes": "#DA94DB", "frequentist": "#3FB8A0", "alert": "#FF9450"},
    },
    "rose and slate": {
        "light": {"bayes": "#C2446A", "frequentist": "#22648F", "alert": "#7A6A00"},
        "dark": {"bayes": "#E8668A", "frequentist": "#79B8E3", "alert": "#E7C14A"},
    },
}
FILL = 0.3
# the colors as drawn: name -> (role, alpha)
DRAWN = {
    "bayes": ("bayes", 1.0),
    "bayes region": ("bayes", FILL),
    "frequentist": ("frequentist", 1.0),
    "frequentist region": ("frequentist", FILL),
    "nominal": ("nominal", 1.0),
    "nominal band": ("nominal", FILL / 2),
    "alert": ("alert", 1.0),
}
VISION = {
    None: "normal",
    "protanomaly": "protanopia",
    "deuteranomaly": "deuteranopia",
    "tritanomaly": "tritanopia",
}
# text family, heading family and its Google Fonts weight, code family
PAIRINGS = {
    "Source Sans 3 + JetBrains Mono": (
        "Source Sans 3",
        "Source Sans 3 SemiBold",
        600,
        "JetBrains Mono",
    ),
    "Source Sans 3 + Source Code Pro": (
        "Source Sans 3",
        "Source Sans 3 SemiBold",
        600,
        "Source Code Pro",
    ),
    "Fira Sans + Fira Code": ("Fira Sans", "Fira Sans SemiBold", 600, "Fira Code"),
    "Alegreya Sans + JetBrains Mono": (
        "Alegreya Sans",
        "Alegreya Sans Medium",
        500,
        "JetBrains Mono",
    ),
}
# the notation of the theory page and docstrings: ruff's allowed confusables
# (pyproject.toml) and the θ, Θ and ∈ the docs write
NOTATION = "αθνρσΘ−×∣–ℓ′∈"
# brand.md §1
TAGLINES = [
    "Bayesian power, frequentist guarantees.",
    "Confidence sets you can trust, from models you already have.",
    "Valid at every θ.",
    "Calibrate any inference model.",
]


def fetch_fonts(folder):
    # family -> (query, number of files it serves)
    queries = {}
    for sans, _, weight, mono in PAIRINGS.values():
        queries[sans] = (f"{sans}:wght@400;{weight}", 2)
        queries[mono] = (mono, 1)
    folder.mkdir(parents=True, exist_ok=True)
    for family, (query, files) in queries.items():
        stem = family.replace(" ", "")
        if len(list(folder.glob(f"{stem}-*.ttf"))) < files:
            # an old user agent is served TrueType files
            request = urllib.request.Request(
                "https://fonts.googleapis.com/css2?family=" + query.replace(" ", "+"),
                headers={"User-Agent": "Mozilla/4.0"},
            )
            css = urllib.request.urlopen(request).read().decode()
            for i, url in enumerate(sorted(set(re.findall(r"https://[^)]*\.ttf", css)))):
                (folder / f"{stem}-{i}.ttf").write_bytes(urllib.request.urlopen(url).read())
    for path in folder.glob("*.ttf"):
        font_manager.fontManager.addfont(str(path))


def colors(palette, theme):
    return THEMES[theme] | PALETTES[palette][theme]


def style(c, family):
    # the matplotlib style of a palette and theme, for 5.2's brand.py to take over
    return {
        "figure.facecolor": c["background"],
        "axes.facecolor": c["background"],
        "axes.edgecolor": c["muted"],
        "axes.labelcolor": c["ink"],
        "text.color": c["ink"],
        "xtick.color": c["muted"],
        "ytick.color": c["muted"],
        "legend.labelcolor": c["ink"],
        "legend.frameon": False,
        "legend.fontsize": 8,
        "font.family": family,
        "lines.linewidth": 2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.prop_cycle": mpl.cycler(color=[c["bayes"], c["frequentist"], c["alert"]]),
    }


# measurements


def drawn(c, name):
    role, alpha = DRAWN[name]
    rgb, background = mpl.colors.to_rgb(c[role]), mpl.colors.to_rgb(c["background"])
    return alpha * np.array(rgb) + (1 - alpha) * np.array(background)


def contrast(rgb, background):
    # WCAG 2.1 relative luminance is CIE Y of sRGB
    pair = [rgb, mpl.colors.to_rgb(background)]
    high, low = sorted(colorspacious.cspace_convert(pair, "sRGB1", "XYZ1")[:, 1], reverse=True)
    return (high + 0.05) / (low + 0.05)


def seen(rgb, deficiency):
    if deficiency is None:
        return rgb
    space = {"name": "sRGB1+CVD", "cvd_type": deficiency, "severity": 100}
    return np.clip(colorspacious.cspace_convert(rgb, space, "sRGB1"), 0, 1)


def measure(c):
    shown = {name: drawn(c, name) for name in DRAWN}
    pairs = [(a, b) for a, b in combinations(DRAWN, 2) if DRAWN[a][0] != DRAWN[b][0]]
    separation = {}
    for deficiency, label in VISION.items():
        distances = {
            (a, b): float(
                colorspacious.deltaE(
                    seen(shown[a], deficiency), seen(shown[b], deficiency), input_space="sRGB1"
                )
            )
            for a, b in pairs
        }
        closest = min(distances, key=distances.__getitem__)
        separation[label] = (round(distances[closest], 1), closest)
    return {
        "contrast": {name: round(contrast(rgb, c["background"]), 2) for name, rgb in shown.items()},
        "separation": separation,
    }


def missing(family):
    path = font_manager.findfont(
        font_manager.FontProperties(family=family), fallback_to_default=False
    )
    charmap = font_manager.get_font(path).get_charmap()
    return [unicodedata.name(ch).lower() for ch in NOTATION if ord(ch) not in charmap]


# the marks, drawn in the unit square; a stroke is a fraction of the mark's side


def stroke(ax, fraction):
    # in points, and at least 4/3 of a pixel, so that a 16 px favicon keeps its lines
    side = ax.bbox.width / ax.figure.dpi * 72
    return max(fraction * side, 4 / 3 * 72 / ax.figure.dpi)


def capped(ax, start, end, cap, color, width):
    # an interval bar: a segment with a perpendicular cap at each end
    (x0, y0), (x1, y1) = start, end
    length = np.hypot(x1 - x0, y1 - y0)
    nx, ny = (y0 - y1) / length * cap, (x1 - x0) / length * cap
    ax.plot([x0, x1], [y0, y1], color=color, lw=width, solid_capstyle="butt")
    for x, y in (start, end):
        ax.plot([x - nx, x + nx], [y - ny, y + ny], color=color, lw=width)


def belt(ax, c):
    width = stroke(ax, 0.014)
    u = np.linspace(0, 1, 200)
    t = 0.12 + 0.8 * u
    center = 0.25 + 0.62 * u + 0.05 * np.sin(np.pi * u)
    low, high = center - 0.13, center + 0.13
    ax.fill_between(t, low, high, color=c["frequentist"], alpha=FILL, lw=0)
    ax.plot(t, low, color=c["frequentist"], lw=width)
    ax.plot(t, high, color=c["frequentist"], lw=width)
    ax.plot([0.08, 0.08, 0.95], [0.95, 0.08, 0.08], color=c["ink"], lw=width)
    y = 0.55
    left, right = np.interp(y, high, t), np.interp(y, low, t)
    ax.plot([0.08, 0.95], [y, y], color=c["ink"], lw=width)
    ax.plot(
        [left, right], [0.08, 0.08], color=c["frequentist"], lw=2.4 * width, solid_capstyle="butt"
    )
    for edge in (left, right):
        ax.plot([edge, edge], [0.08, y], color=c["frequentist"], lw=0.6 * width, ls=(0, (2, 2)))


def monogram(ax, c):
    width = stroke(ax, 0.028)
    capped(ax, (0.38, 0.1), (0.38, 0.9), 0.07, c["frequentist"], width)
    capped(ax, (0.18, 0.66), (0.62, 0.66), 0.07, c["frequentist"], width)
    y = np.linspace(0.1, 0.56, 200)
    bowl = 0.38 + 0.44 * np.exp(-0.5 * ((y - 0.31) / 0.085) ** 2)
    ax.fill_betweenx(y, 0.38, bowl, color=c["bayes"], alpha=FILL, lw=0)
    ax.plot(bowl, y, color=c["bayes"], lw=width)


def sparkle(ax, c):
    width = stroke(ax, 0.028)
    s = np.linspace(0, 2 * np.pi, 400)
    star = np.c_[0.5 + 0.42 * np.cos(s) ** 3, 0.5 + 0.42 * np.sin(s) ** 3]
    ax.add_patch(Polygon(star, facecolor=c["bayes"], alpha=FILL, lw=0))
    ax.add_patch(Polygon(star, fill=False, edgecolor=c["bayes"], lw=width / 2))
    capped(ax, (0.1, 0.5), (0.9, 0.5), 0.07, c["frequentist"], width)
    capped(ax, (0.5, 0.1), (0.5, 0.9), 0.07, c["frequentist"], width)
    ax.plot(0.5, 0.5, "o", color=c["bayes"], ms=1.5 * width)


def level_sets(ax, c):
    width = stroke(ax, 0.028)
    for scale, alpha in ((0.86, 0.18), (0.62, 0.32), (0.38, 0.55)):
        ax.add_patch(
            Ellipse(
                (0.47, 0.46), scale, 0.62 * scale, angle=32, color=c["bayes"], alpha=alpha, lw=0
            )
        )
    ax.add_patch(
        Ellipse((0.55, 0.53), 0.7, 0.5, angle=32, fill=False, color=c["frequentist"], lw=width)
    )


MARKS = {
    "A. The belt": belt,
    "B. f + b": monogram,
    "C. The sparkle": sparkle,
    "D. Level sets": level_sets,
}


def raster(draw, c, pixels):
    fig = Figure(figsize=(1, 1), dpi=pixels, facecolor=c["background"])
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    draw(ax, c)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())


# pages


def marks_page(out, heading):
    palette = next(iter(PALETTES))
    rows = [(name, draw, theme) for name, draw in MARKS.items() for theme in THEMES]
    # at 150 dpi each raster axes is about 262 px wide, so a 256 px raster keeps every pixel
    fig = plt.figure(figsize=(14, 3 * len(rows) + 0.6), dpi=150)
    title, *bands = fig.subfigures(len(rows) + 1, 1, height_ratios=[0.2] + [1] * len(rows))
    title.suptitle(
        f"Marks in the palette “{palette}”, rasterized at 16, 64 and 256 px and shown at one size",
        family=heading,
        size=16,
    )
    for band, (name, draw, theme) in zip(bands, rows, strict=True):
        c = colors(palette, theme)
        band.set_facecolor(c["background"])
        axes = band.subplots(1, 4, width_ratios=[1, 1, 1, 2.4])
        for ax, pixels in zip(axes[:3], (16, 64, 256), strict=True):
            ax.imshow(raster(draw, c, pixels), interpolation="nearest")
            ax.set_axis_off()
            ax.set_title(f"{pixels} px", color=c["muted"], family=heading, size=9)
        word = axes[3]
        word.set_axis_off()
        word.text(
            0.05, 0.85, f"{name} · {theme}", family=heading, size=11, color=c["muted"], va="top"
        )
        word.text(0.05, 0.4, "fabulous", family=heading, size=40, color=c["ink"], va="center")
    fig.savefig(out / "marks.png", facecolor="white")
    plt.close(fig)


def sample(panel, c):
    # the sample figure on the right of a panel; returns the axes left for the legend
    grid = panel.add_gridspec(
        2,
        2,
        width_ratios=[1, 1.15],
        height_ratios=[0.42, 0.58],
        hspace=0.08,
        left=0.03,
        right=0.97,
        top=0.85,
        bottom=0.12,
    )
    top = panel.add_subplot(grid[0, 1])
    bottom = panel.add_subplot(grid[1, 1], sharex=top)
    theta = np.linspace(-3, 3, 400)
    coverage = 0.9 - 0.12 * np.exp(-0.5 * ((theta - 1.8) / 0.4) ** 2)
    # brand.md §4: the nominal level with the Monte Carlo band of a coverage estimate,
    # here from n = 500 held-out points, ±1.96 √(0.9 × 0.1 / 500)
    half = 1.96 * np.sqrt(0.9 * 0.1 / 500)
    top.axhspan(0.9 - half, 0.9 + half, color=c["nominal"], alpha=FILL / 2, lw=0)
    for edge in (0.9 - half, 0.9 + half):
        top.axhline(edge, color=c["nominal"], lw=0.6)
    top.axhline(0.9, color=c["nominal"], lw=1.2, ls=(0, (4, 3)), label="nominal level")
    top.fill_between(
        theta,
        coverage,
        0.9 - half,
        where=coverage < 0.9 - half,
        color=c["alert"],
        lw=0,
        label="under-coverage",
    )
    top.plot(theta, coverage, color=c["ink"], lw=1.5, label="coverage")
    top.set_ylim(0.74, 0.96)
    top.legend(loc="lower left")
    posterior = np.exp(-0.5 * ((theta - 0.4) / 0.6) ** 2)
    bottom.fill_between(
        theta, posterior, where=np.abs(theta - 0.4) < 1.0, color=c["bayes"], alpha=FILL, lw=0
    )
    # the region's outline: its sides and base, below the posterior that bounds its top
    edges = np.array([-0.6, 1.4])
    tops = np.exp(-0.5 * ((edges - 0.4) / 0.6) ** 2)
    bottom.plot(
        [edges[0], edges[0], edges[1], edges[1]], [tops[0], 0, 0, tops[1]], color=c["bayes"], lw=1
    )
    bottom.plot(theta, posterior, color=c["bayes"], label="posterior and region")
    bottom.plot(
        [-0.9, 1.9],
        [-0.12, -0.12],
        color=c["frequentist"],
        lw=5,
        solid_capstyle="butt",
        label="confidence set",
    )
    bottom.set(xlim=(-3, 3), ylim=(-0.25, 1.1), xlabel="θ")
    bottom.legend(loc="upper left")
    for ax in (top, bottom):
        ax.set_yticks([])
    top.tick_params(labelbottom=False)
    return panel.add_subplot(grid[:, 0])


def palettes_page(out, text, heading):
    measured = {}
    fig = plt.figure(figsize=(16, 15), dpi=100)
    title, body = fig.subfigures(2, 1, height_ratios=[0.04, 1])
    title.suptitle(
        "Palettes: Bayes, frequentist and alert, with the nominal level", family=heading, size=18
    )
    panels = body.subfigures(len(PALETTES), len(THEMES), wspace=0.02, hspace=0.02)
    for row, palette in zip(panels, PALETTES, strict=True):
        for panel, theme in zip(row, THEMES, strict=True):
            c = colors(palette, theme)
            measured[palette, theme] = m = measure(c)
            panel.set_facecolor(c["background"])
            with plt.rc_context(style(c, text)):
                panel.suptitle(f"{palette} · {theme}", x=0.03, ha="left", size=13, family=heading)
                info = sample(panel, c)
                info.set_axis_off()
                for k, name in enumerate(DRAWN):
                    info.add_patch(
                        plt.Rectangle((0, 0.88 - 0.1 * k), 0.12, 0.07, color=drawn(c, name))
                    )
                    info.text(
                        0.16,
                        0.915 - 0.1 * k,
                        f"{name}  {m['contrast'][name]}:1",
                        size=9,
                        va="center",
                    )
                for j, (deficiency, label) in enumerate(list(VISION.items())[1:]):
                    for k, name in enumerate(DRAWN):
                        info.add_patch(
                            plt.Rectangle(
                                (0.34 * j + 0.045 * k, 0.02),
                                0.04,
                                0.07,
                                color=seen(drawn(c, name), deficiency),
                            )
                        )
                    info.text(
                        0.34 * j,
                        0.12,
                        f"{label}  ΔE {m['separation'][label][0]}",
                        size=8,
                        color=c["muted"],
                    )
    fig.savefig(out / "palettes.png", facecolor="white")
    plt.close(fig)
    return measured


def type_page(out):
    c = THEMES["light"]
    fig = plt.figure(figsize=(16, 13), dpi=100, facecolor=c["background"])
    glyphs = {}
    for k, (label, (sans, heading, _, mono)) in enumerate(PAIRINGS.items()):
        glyphs[label] = {family: missing(family) for family in (sans, mono)}
        absent = "; ".join(f"{f} lacks {', '.join(m)}" for f, m in glyphs[label].items() if m)
        y = 0.95 - 0.19 * k
        fig.text(
            0.04,
            y,
            f"{label}: {absent or 'has all of the notation'}",
            family=sans,
            size=11,
            color=c["muted"],
        )
        fig.text(0.04, y - 0.045, "Valid at every θ", family=heading, size=26, color=c["ink"])
        fig.text(
            0.04,
            y - 0.09,
            "A confidence set covers the true θ with probability at least 1 − α, at "
            "every θ, whatever the prior and the model.",
            family=sans,
            size=14,
            color=c["ink"],
        )
        fig.text(
            0.04,
            y - 0.14,
            "sets = calibrator.confidence_sets(x, grid, level=0.9)  # 1 − α at every θ",
            family=mono,
            size=13,
            color=c["ink"],
            bbox={"facecolor": c["code"], "edgecolor": "none", "pad": 6},
        )
    sans, heading, _, _ = next(iter(PAIRINGS.values()))
    fig.text(0.04, 0.17, "Taglines (brand.md §1)", family=sans, size=11, color=c["muted"])
    for k, tagline in enumerate(TAGLINES):
        fig.text(
            0.04, 0.13 - 0.035 * k, f"{k + 1}. {tagline}", family=heading, size=15, color=c["ink"]
        )
    fig.savefig(out / "type.png", facecolor=c["background"])
    plt.close(fig)
    return glyphs


def write_measurements(out, measured, glyphs):
    lines = [
        "# Measurements of the identity board",
        "",
        "Written by `board.py`, whose docstring defines each column. Contrast is against "
        "the theme's background; separation is the smallest CAM02-UCS distance between "
        "drawn colors of different roles, with the pair that reaches it.",
        "",
        "| Palette | Theme | "
        + " | ".join(f"Contrast, {n}" for n in DRAWN)
        + " | "
        + " | ".join(f"Separation, {v}" for v in VISION.values())
        + " |",
        "|---|---|" + "---|" * (len(DRAWN) + len(VISION)),
    ]
    for (palette, theme), m in measured.items():
        separation = [f"{d} ({a} / {b})" for d, (a, b) in m["separation"].values()]
        lines.append(
            f"| {palette} | {theme} | "
            + " | ".join(str(m["contrast"][n]) for n in DRAWN)
            + " | "
            + " | ".join(separation)
            + " |"
        )
    lines += ["", "Glyphs of the notation (`NOTATION`) that each font lacks:", ""]
    fonts = {family: absent for pair in glyphs.values() for family, absent in pair.items()}
    lines += [
        f"* {family}: {', '.join(absent) or 'none'}" for family, absent in sorted(fonts.items())
    ]
    (out / "measurements.md").write_text("\n".join(lines) + "\n")


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    fetch_fonts(out / "fonts")
    text, heading, _, _ = next(iter(PAIRINGS.values()))
    marks_page(out, heading)
    measured = palettes_page(out, text, heading)
    glyphs = type_page(out)
    write_measurements(out, measured, glyphs)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
