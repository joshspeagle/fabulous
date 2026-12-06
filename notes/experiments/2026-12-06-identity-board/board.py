"""The identity board of milestone 5.1: the options of docs/design/brand.md, rendered.

Question: which mark, palette and type pairing should fabulous use? Josh picks
(DECISIONS #13); this script renders the options and measures what can be measured.

Design. Three pages:

* marks.png: the four mark directions of brand.md §3 at 16, 64 and 256 px, in the light
  and dark themes, beside the word mark, in the first palette;
* palettes.png: three palettes of the two semantic colors (Bayes, frequentist), the
  neutral (the nominal level) and the alert (under-coverage), each in both themes, with
  a sample figure, the colors as seen with the three common color-vision deficiencies,
  and the measurements below;
* type.png: three pairings of a humanist sans for text with a monospace for code, all
  with the Greek of the theory page.

Measurements (palettes.json):

* contrast against the theme's background by the WCAG 2.1 formula. WCAG 2.1 asks 3:1
  of graphical objects (SC 1.4.11) and 4.5:1 of body text (SC 1.4.3); a semantic color
  is drawn as lines and fills, and used as text only where it reaches 4.5:1;
* the smallest perceptual distance between any two of the four colors, in CAM02-UCS
  (ΔE ≈ 1 is about one just-noticeable difference), with normal vision and with
  protanopia, deuteranopia and tritanopia simulated at full severity (Machado et al.
  2009, as implemented by colorspacious). No pass mark is set: the distances compare
  the palettes, and 5.2 sets the check of the chosen one.

Run: python board.py OUT_DIR. The fonts are fetched from Google Fonts into OUT_DIR/fonts
on the first run. Needs matplotlib and colorspacious.
"""

import json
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
from matplotlib.patches import Ellipse, Polygon

THEMES = {
    "light": {"background": "#FBFAF7", "ink": "#1C1E24", "muted": "#5B606B"},
    "dark": {"background": "#15171C", "ink": "#ECEAE4", "muted": "#A3A8B3"},
}
# each color in its light and dark variant
PALETTES = {
    "indigo and amber": {
        "bayes": ("#4B48C6", "#A3A1FF"),
        "frequentist": ("#A85800", "#F5A742"),
        "nominal": ("#3D424C", "#C9CDD4"),
        "alert": ("#8C1C13", "#FF5C9A"),
    },
    "plum and teal": {
        "bayes": ("#8A3A8C", "#DA94DB"),
        "frequentist": ("#00776A", "#3FB8A0"),
        "nominal": ("#3D424C", "#C9CDD4"),
        "alert": ("#C94A00", "#FF9450"),
    },
    "rose and slate": {
        "bayes": ("#C2446A", "#E8668A"),
        "frequentist": ("#22648F", "#79B8E3"),
        "nominal": ("#3D424C", "#C9CDD4"),
        "alert": ("#7A6A00", "#E7C14A"),
    },
}
# text, heading and code families; the heading weight is its own family where the
# static files of Google Fonts name it so
PAIRINGS = {
    "Source Sans 3 + Source Code Pro": (
        "Source Sans 3",
        "Source Sans 3 SemiBold",
        "Source Code Pro",
    ),
    "Fira Sans + Fira Code": ("Fira Sans", "Fira Sans SemiBold", "Fira Code"),
    "Alegreya Sans + JetBrains Mono": ("Alegreya Sans", "Alegreya Sans Medium", "JetBrains Mono"),
}
# the notation of the theory page and docstrings: ruff's allowed confusables, and ∈
NOTATION = "αθνρσΘ−×∣–ℓ′∈"
FONTS = [
    "Source+Sans+3:wght@400;600",
    "Source+Code+Pro",
    "Fira+Sans:wght@400;600",
    "Fira+Code",
    "Alegreya+Sans:wght@400;500",
    "JetBrains+Mono",
]
TAGLINES = [
    "Bayesian power, frequentist guarantees.",
    "Confidence sets you can trust, from models you already have.",
    "Valid at every θ.",
    "Calibrate any inference model.",
]
DEFICIENCIES = ["protanomaly", "deuteranomaly", "tritanomaly"]
# at full severity the anomalies are the anopias
SEEN_AS = {
    "protanomaly": "protanopia",
    "deuteranomaly": "deuteranopia",
    "tritanomaly": "tritanopia",
}


def fetch_fonts(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for family in FONTS:
        stem = family.split(":")[0].replace("+", "")
        if not list(folder.glob(f"{stem}-*.ttf")):
            # an old user agent is served TrueType files
            request = urllib.request.Request(
                f"https://fonts.googleapis.com/css2?family={family}",
                headers={"User-Agent": "Mozilla/4.0"},
            )
            css = urllib.request.urlopen(request).read().decode()
            for i, url in enumerate(sorted(set(re.findall(r"https://[^)]*\.ttf", css)))):
                (folder / f"{stem}-{i}.ttf").write_bytes(urllib.request.urlopen(url).read())
    for path in folder.glob("*.ttf"):
        font_manager.fontManager.addfont(str(path))


def colors(palette, theme):
    k = 0 if theme == "light" else 1
    return {name: pair[k] for name, pair in PALETTES[palette].items()} | THEMES[theme]


def contrast(color, background):
    def luminance(hex_color):
        rgb = np.array(mpl.colors.to_rgb(hex_color))
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        return linear @ [0.2126, 0.7152, 0.0722]

    high, low = sorted([luminance(color), luminance(background)], reverse=True)
    return (high + 0.05) / (low + 0.05)


def simulate(hex_color, deficiency):
    rgb = np.array(mpl.colors.to_rgb(hex_color))
    if deficiency is None:
        return rgb
    space = {"name": "sRGB1+CVD", "cvd_type": deficiency, "severity": 100}
    return np.clip(colorspacious.cspace_convert(rgb, space, "sRGB1"), 0, 1)


def separation(hexes, deficiency):
    seen = [simulate(h, deficiency) for h in hexes]
    return min(
        float(colorspacious.deltaE(a, b, input_space="sRGB1")) for a, b in combinations(seen, 2)
    )


# the marks, drawn in the unit square


def belt(ax, c, width):
    t = np.linspace(0.12, 0.92, 200)
    center = 0.25 + 0.62 * (t - 0.12) / 0.8 + 0.05 * np.sin(np.pi * (t - 0.12) / 0.8)
    low, high = center - 0.13, center + 0.13
    ax.fill_between(t, low, high, color=c["frequentist"], alpha=0.28, lw=0)
    ax.plot(t, low, color=c["frequentist"], lw=width)
    ax.plot(t, high, color=c["frequentist"], lw=width)
    ax.plot(
        [0.08, 0.08, 0.95],
        [0.95, 0.08, 0.08],
        color=c["ink"],
        lw=width,
        solid_capstyle="round",
        solid_joinstyle="round",
    )
    y = 0.55
    left, right = np.interp(y, high, t), np.interp(y, low, t)
    ax.plot([0.08, 0.95], [y, y], color=c["bayes"], lw=width)
    ax.plot(
        [left, right], [0.08, 0.08], color=c["frequentist"], lw=2.4 * width, solid_capstyle="butt"
    )
    for edge in (left, right):
        ax.plot([edge, edge], [0.08, y], color=c["frequentist"], lw=0.6 * width, ls=(0, (2, 2)))


def monogram(ax, c, width):
    stem, cap = 0.38, 0.07
    ax.plot([stem, stem], [0.1, 0.9], color=c["frequentist"], lw=2 * width, solid_capstyle="butt")
    for y in (0.1, 0.9):
        ax.plot([stem - cap, stem + cap], [y, y], color=c["frequentist"], lw=2 * width)
    ax.plot([0.18, 0.62], [0.66, 0.66], color=c["frequentist"], lw=2 * width, solid_capstyle="butt")
    for x in (0.18, 0.62):
        ax.plot([x, x], [0.66 - cap, 0.66 + cap], color=c["frequentist"], lw=2 * width)
    y = np.linspace(0.1, 0.56, 200)
    bowl = stem + 0.44 * np.exp(-0.5 * ((y - 0.31) / 0.085) ** 2)
    ax.fill_betweenx(y, stem, bowl, color=c["bayes"], alpha=0.35, lw=0)
    ax.plot(bowl, y, color=c["bayes"], lw=2 * width)


def sparkle(ax, c, width):
    s = np.linspace(0, 2 * np.pi, 400)
    star = np.c_[0.5 + 0.42 * np.cos(s) ** 3, 0.5 + 0.42 * np.sin(s) ** 3]
    ax.add_patch(Polygon(star, color=c["bayes"], alpha=0.3, lw=0))
    arm, cap = 0.4, 0.07
    for dx, dy in ((1, 0), (0, 1)):
        ax.plot(
            [0.5 - arm * dx, 0.5 + arm * dx],
            [0.5 - arm * dy, 0.5 + arm * dy],
            color=c["frequentist"],
            lw=2 * width,
            solid_capstyle="butt",
        )
        for sign in (-1, 1):
            x, y = 0.5 + sign * arm * dx, 0.5 + sign * arm * dy
            ax.plot(
                [x - cap * dy, x + cap * dy],
                [y - cap * dx, y + cap * dx],
                color=c["frequentist"],
                lw=2 * width,
            )
    ax.plot(0.5, 0.5, "o", color=c["bayes"], ms=3 * width)


def level_sets(ax, c, width):
    for scale, alpha in ((0.86, 0.18), (0.62, 0.32), (0.38, 0.55)):
        ax.add_patch(
            Ellipse(
                (0.47, 0.46), scale, 0.62 * scale, angle=32, color=c["bayes"], alpha=alpha, lw=0
            )
        )
    ax.add_patch(
        Ellipse((0.55, 0.53), 0.7, 0.5, angle=32, fill=False, color=c["frequentist"], lw=2 * width)
    )


MARKS = {
    "A. The belt": belt,
    "B. f + b": monogram,
    "C. The sparkle": sparkle,
    "D. Level sets": level_sets,
}


def square(ax, background):
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.set_facecolor(background)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def raster(draw, c, pixels):
    # the mark drawn at its true pixel size, to be shown magnified
    fig = plt.figure(figsize=(1, 1), dpi=pixels)
    ax = fig.add_axes((0, 0, 1, 1))
    square(ax, c["background"])
    fig.set_facecolor(c["background"])
    # a mark is one inch at `pixels` dpi, so a width in points is a fixed fraction of it;
    # below 48 px the strokes thicken to stay at least a pixel wide
    draw(ax, c, width=max(1.0, 48 / pixels))
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())
    plt.close(fig)
    return image


def marks_page(out, text_font):
    palette = next(iter(PALETTES))
    rows = [(name, draw, theme) for name, draw in MARKS.items() for theme in THEMES]
    fig, axes = plt.subplots(
        len(rows),
        4,
        figsize=(14, 3 * len(rows)),
        gridspec_kw={"width_ratios": [1, 1, 1, 2.4], "hspace": 0.25, "top": 0.975, "bottom": 0.01},
    )
    fig.suptitle(
        f"Marks in the palette \u201c{palette}\u201d, rasterized at 16, 64 and "
        "256 px and shown at one size",
        family=text_font,
        size=16,
        y=0.995,
    )
    for row, (name, draw, theme) in zip(axes, rows, strict=True):
        c = colors(palette, theme)
        top, bottom = row[0].get_position().y1, row[0].get_position().y0
        fig.patches.append(
            plt.Rectangle(
                (0, bottom - 0.004),
                1,
                top - bottom + 0.014,
                transform=fig.transFigure,
                color=c["background"],
                zorder=-1,
            )
        )
        for ax, pixels in zip(row[:3], (16, 64, 256), strict=True):
            ax.imshow(raster(draw, c, pixels), interpolation="nearest")
            ax.set_axis_off()
            ax.set_title(f"{pixels} px", color=c["muted"], family=text_font, size=9)
        word = row[3]
        word.set_axis_off()
        word.text(
            0.05,
            0.9,
            f"{name} \u00b7 {theme}",
            family=text_font,
            size=11,
            color=c["muted"],
            va="top",
        )
        word.text(0.05, 0.5, "fabulous", family=text_font, size=40, color=c["ink"], va="center")
        word.text(
            0.05,
            0.18,
            TAGLINES[list(MARKS).index(name)],
            family=text_font,
            size=12,
            color=c["muted"],
            va="center",
        )
    fig.savefig(out / "marks.png", facecolor="white")
    plt.close(fig)


def sample(fig, rect, c):
    x0, y0, width, height = rect
    top = fig.add_axes((x0, y0 + 0.62 * height, width, 0.38 * height))
    bottom = fig.add_axes((x0, y0, width, 0.55 * height), sharex=top)
    theta = np.linspace(-3, 3, 400)
    coverage = 0.9 - 0.12 * np.exp(-0.5 * ((theta - 1.8) / 0.4) ** 2)
    top.plot(theta, coverage, color=c["ink"], lw=1.5, label="coverage")
    top.axhline(0.9, color=c["nominal"], lw=1.2, ls=(0, (4, 3)), label="nominal level")
    top.fill_between(
        theta,
        coverage,
        0.9,
        where=coverage < 0.88,
        color=c["alert"],
        alpha=0.5,
        lw=0,
        label="under-coverage",
    )
    top.set_ylim(0.74, 0.96)
    posterior = np.exp(-0.5 * ((theta - 0.4) / 0.6) ** 2)
    bottom.fill_between(
        theta, posterior, where=np.abs(theta - 0.4) < 1.0, color=c["bayes"], alpha=0.3, lw=0
    )
    bottom.plot(theta, posterior, color=c["bayes"], lw=2, label="posterior")
    bottom.plot(
        [-0.9, 1.9],
        [-0.12, -0.12],
        color=c["frequentist"],
        lw=5,
        solid_capstyle="butt",
        label="confidence set",
    )
    bottom.set(xlim=(-3, 3), ylim=(-0.25, 1.1))
    bottom.set_xlabel("θ", color=c["ink"])
    for ax, place in ((top, "lower left"), (bottom, "upper left")):
        ax.set_facecolor(c["background"])
        ax.tick_params(colors=c["muted"], labelsize=7)
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(c["muted"])
        ax.legend(fontsize=7, frameon=False, labelcolor=c["ink"], loc=place)
    top.tick_params(labelbottom=False)


def palettes_page(out, text_font):
    measured = {}
    fig = plt.figure(figsize=(16, 15), dpi=100)
    fig.suptitle(
        "Palettes: Bayes, frequentist, nominal level, alert", family=text_font, size=18, y=0.985
    )
    names = ["bayes", "frequentist", "nominal", "alert"]
    for p, palette in enumerate(PALETTES):
        measured[palette] = {}
        for t, theme in enumerate(THEMES):
            c = colors(palette, theme)
            hexes = [c[n] for n in names]
            ratios = {n: round(contrast(c[n], c["background"]), 2) for n in names}
            distances = {
                SEEN_AS.get(d, "normal"): round(separation(hexes, d), 1)
                for d in [None, *DEFICIENCIES]
            }
            measured[palette][theme] = {
                "colors": dict(zip(names, hexes, strict=True)),
                "contrast": ratios,
                "min_delta_e": distances,
            }
            x0, y0 = 0.03 + 0.49 * t, 0.95 - (p + 1) * 0.31
            panel = fig.add_axes((x0, y0, 0.46, 0.29))
            panel.set_facecolor(c["background"])
            panel.set_xticks([])
            panel.set_yticks([])
            panel.text(
                0.02,
                0.95,
                f"{palette} · {theme}",
                color=c["ink"],
                size=13,
                family=text_font,
                weight="semibold",
                transform=panel.transAxes,
                va="top",
            )
            for k, n in enumerate(names):
                panel.add_patch(
                    plt.Rectangle(
                        (0.02, 0.72 - 0.15 * k), 0.06, 0.11, color=c[n], transform=panel.transAxes
                    )
                )
                panel.text(
                    0.1,
                    0.775 - 0.15 * k,
                    f"{n}  {c[n]}  {ratios[n]}:1",
                    size=9,
                    color=c["ink"],
                    family=text_font,
                    transform=panel.transAxes,
                    va="center",
                )
            for j, d in enumerate(DEFICIENCIES):
                for k, n in enumerate(names):
                    panel.add_patch(
                        plt.Rectangle(
                            (0.02 + 0.035 * k + 0.16 * j, 0.06),
                            0.03,
                            0.07,
                            color=simulate(c[n], d),
                            transform=panel.transAxes,
                        )
                    )
                panel.text(
                    0.02 + 0.16 * j,
                    0.15,
                    f"{SEEN_AS[d]}  ΔE {distances[SEEN_AS[d]]}",
                    size=8,
                    color=c["muted"],
                    family=text_font,
                    transform=panel.transAxes,
                )
            sample(fig, (x0 + 0.23, y0 + 0.03, 0.215, 0.23), c)
    fig.savefig(out / "palettes.png", facecolor="white")
    plt.close(fig)
    (out / "palettes.json").write_text(json.dumps(measured, indent=2, ensure_ascii=False))


def missing(family):
    path = font_manager.findfont(
        font_manager.FontProperties(family=family), fallback_to_default=False
    )
    charmap = font_manager.get_font(path).get_charmap()
    return "".join(ch for ch in NOTATION if ord(ch) not in charmap)


def type_page(out):
    fig = plt.figure(figsize=(16, 10), dpi=100)
    c = THEMES["light"]
    fig.set_facecolor(c["background"])
    glyphs = {}
    for k, (label, (sans, heading, mono)) in enumerate(PAIRINGS.items()):
        glyphs[label] = {family: missing(family) for family in (sans, mono)}
        absent = "; ".join(
            f"{f} lacks " + ", ".join(unicodedata.name(ch).lower() for ch in m)
            for f, m in glyphs[label].items()
            if m
        )
        y = 0.9 - 0.31 * k
        fig.text(
            0.04,
            y,
            f"{label}: {absent or 'has all of the notation'}",
            family=sans,
            size=11,
            color=c["muted"],
        )
        fig.text(0.04, y - 0.06, "Valid at every θ", family=heading, size=28, color=c["ink"])
        fig.text(
            0.04,
            y - 0.12,
            "A confidence set covers the true θ with probability at least 1 − α, at "
            "every θ, whatever the prior and the model.",
            family=sans,
            size=14,
            color=c["ink"],
        )
        fig.text(
            0.04,
            y - 0.19,
            "sets = calibrator.confidence_sets(x, grid, level=0.9)  # 1 − α at every θ",
            family=mono,
            size=13,
            color=c["ink"],
            bbox={"facecolor": "#EFECE4", "edgecolor": "none", "pad": 6},
        )
    fig.savefig(out / "type.png", facecolor=c["background"])
    plt.close(fig)
    (out / "type.json").write_text(json.dumps(glyphs, indent=2, ensure_ascii=False))


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    fetch_fonts(out / "fonts")
    text_font = PAIRINGS[next(iter(PAIRINGS))][1]
    marks_page(out, text_font)
    palettes_page(out, text_font)
    type_page(out)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
