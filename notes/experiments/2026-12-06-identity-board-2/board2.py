"""The identity board, round 2 (issue #62): palettes without brown, and word marks.

Question: after Josh's ruling on round 1 (#51, 2026-12-06), which palette of the rose and
slate family, and which word mark, should fabulous use? Josh adopted tagline 1, Source
Sans 3 with JetBrains Mono and mark B; he asked for rose and slate, perhaps rotated, with
no brown in the light theme, and for a word mark in the palette rather than plain text.

Design. Two pages and one table, written to OUT_DIR with round 1's board.py, whose
docstring defines the measurements. Round 1 stays as it was rendered, its record, so
where it lacks a parameter (the font weight, the colors in the table) this script has its
own function:

* palettes.png: four palettes, each in both themes, with round 1's sample figure;
* wordmarks.png: four word marks and two lockups with mark B, in both themes, in the
  first palette;
* measurements.md: contrast and separation, as in round 1.

The palettes are tune.py's, whose docstring states how they were chosen.

Run: python board2.py OUT_DIR. Needs matplotlib and colorspacious, and fetches Source
Sans 3 from Google Fonts into OUT_DIR/fonts on the first run.
"""

import importlib
import json
import pathlib
import re
import sys
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.textpath import TextPath, text_to_path

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "2026-12-06-identity-board"))
board = importlib.import_module("board")

FILL = board.FILL
WORD = "fabulous"
# the word marks' face: Source Sans 3, the text face Josh adopted, at its bold weight
FACE = "Source Sans 3"
WEIGHT = 700


def fetch_face(folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"SourceSans3-{WEIGHT}.ttf"
    if not path.exists():
        # an old user agent is served TrueType files, as in round 1
        request = urllib.request.Request(
            f"https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@{WEIGHT}",
            headers={"User-Agent": "Mozilla/4.0"},
        )
        css = urllib.request.urlopen(request).read().decode()
        url = re.search(r"https://[^)]*\.ttf", css).group(0)
        path.write_bytes(urllib.request.urlopen(url).read())
    font_manager.fontManager.addfont(str(path))
    return font_manager.FontProperties(fname=str(path))


def letters(face):
    # each letter's outline in units of the font size, and the word's width; a letter
    # starts where the word up to and including it ends, less its own width, so that the
    # kerning of each pair is kept
    big = face.copy()
    big.set_size(100)

    def advance(text):
        return text_to_path.get_text_width_height_descent(text, big, ismath=False)[0] / 100

    paths = [
        TextPath((advance(WORD[: k + 1]) - advance(ch), 0), ch, size=1, prop=face)
        for k, ch in enumerate(WORD)
    ]
    return paths, advance(WORD)


def lettering(ax, c, face):
    # f frequentist, b Bayes, the rest ink
    paths, width = letters(face)
    for path, ch in zip(paths, WORD, strict=True):
        color = {"f": c["frequentist"], "b": c["bayes"]}.get(ch, c["ink"])
        ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none"))
    return paths, width


def two_inks(ax, c, face):
    return lettering(ax, c, face)[1]


def error_bar_f(ax, c, face):
    # the f's crossbar drawn as an error bar with caps, wider than the glyph
    paths, width = lettering(ax, c, face)
    box = paths[0].get_extents()
    # the crossbar's top is at the x-height, the top of the a
    crossbar = paths[1].get_extents().y1 - 0.04
    board.capped(
        ax, (box.x0 - 0.08, crossbar), (box.x1 + 0.08, crossbar), 0.08, c["frequentist"], 4
    )
    return width


def posterior_and_set(ax, c, face):
    # a posterior under the word, with the calibrated set below it, wider than its
    # central region: the set the package returns from the density the model gives
    width = lettering(ax, c, face)[1]
    x = np.linspace(0, width, 300)
    center = 0.55 * width
    base = -0.4
    density = base + 0.28 * np.exp(-0.5 * ((x - center) / (0.12 * width)) ** 2)
    ax.fill_between(x, base, density, color=c["bayes"], alpha=FILL, lw=0)
    ax.plot(x, density, color=c["bayes"], lw=2)
    half = 0.22 * width
    y = base - 0.08
    board.capped(ax, (center - half, y), (center + half, y), 0.05, c["frequentist"], 3)
    return width


def set_holds_fab(ax, c, face):
    # a frequentist region, outlined, around "fab": the confidence set holds the name
    paths, width = lettering(ax, c, face)
    left, right = paths[0].get_extents().x0 - 0.05, paths[2].get_extents().x1 + 0.05
    ax.add_patch(
        Rectangle((left, -0.08), right - left, 0.92, facecolor=c["frequentist"], alpha=FILL, lw=0)
    )
    for y in (-0.08, 0.84):
        board.capped(ax, (left, y), (right, y), 0.05, c["frequentist"], 2)
    return width


def mark(panel, rect, c):
    ax = panel.add_axes(rect, xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    board.monogram(ax, c)


def word(draw, rect=(0.1, 0.08, 0.8, 0.72), ylim=(-0.6, 1.0)):
    # a word mark on its own axes of a panel, in units of the font size
    def place(panel, c, face):
        ax = panel.add_axes(rect)
        width = draw(ax, c, face)
        ax.set(xlim=(-0.15, width + 0.15), ylim=ylim, aspect="equal")
        ax.set_axis_off()

    return place


def beside(panel, c, face):
    mark(panel, (0.06, 0.18, 0.2, 0.62), c)
    word(two_inks, (0.3, 0.2, 0.62, 0.6), (-0.3, 1.0))(panel, c, face)


def above(panel, c, face):
    mark(panel, (0.42, 0.52, 0.16, 0.4), c)
    word(posterior_and_set, (0.25, 0.04, 0.5, 0.48), (-0.6, 0.95))(panel, c, face)


ROWS = {
    "W1. Two inks": word(two_inks),
    "W2. The f's crossbar as an error bar": word(error_bar_f),
    "W3. A posterior and its calibrated set": word(posterior_and_set),
    "W4. The set holds fab": word(set_holds_fab),
    "L1. Mark beside W1": beside,
    "L2. Mark above W3": above,
}


def wordmarks_page(out, face, palette):
    fig = plt.figure(figsize=(16, 3.2 * len(ROWS) + 0.6), dpi=100)
    title, *bands = fig.subfigures(len(ROWS) + 1, 1, height_ratios=[0.25] + [1] * len(ROWS))
    title.suptitle(f"Word marks and lockups in “{palette}”, Source Sans 3 Bold", size=18)
    for band, (name, draw) in zip(bands, ROWS.items(), strict=True):
        for panel, theme in zip(band.subfigures(1, 2, wspace=0.02), board.THEMES, strict=True):
            c = board.colors(palette, theme)
            panel.set_facecolor(c["background"])
            panel.text(0.03, 0.9, f"{name} · {theme}", size=11, color=c["muted"], va="top")
            draw(panel, c, face)
    fig.savefig(out / "wordmarks.png", facecolor="white")
    plt.close(fig)


def write_measurements(out, measured):
    lines = [
        "# Measurements of the identity board, round 2",
        "",
        "Written by `board2.py` with round 1's measurements (round 1's `board.py` "
        "docstring defines them). Contrast is against the theme's background; separation "
        "is the smallest CAM02-UCS distance between drawn colors of different roles, with "
        "the pair that reaches it.",
        "",
        "| Palette | Theme | Bayes | frequentist | alert | "
        + " | ".join(f"Contrast, {n}" for n in board.DRAWN)
        + " | "
        + " | ".join(f"Separation, {v}" for v in board.VISION.values())
        + " |",
        "|---|---|---|---|---|" + "---|" * (len(board.DRAWN) + len(board.VISION)),
    ]
    for (palette, theme), m in measured.items():
        colors = board.PALETTES[palette][theme]
        separation = [f"{d} ({a} / {b})" for d, (a, b) in m["separation"].values()]
        lines.append(
            f"| {palette} | {theme} | {colors['bayes']} | {colors['frequentist']} | "
            f"{colors['alert']} | "
            + " | ".join(str(m["contrast"][n]) for n in board.DRAWN)
            + " | "
            + " | ".join(separation)
            + " |"
        )
    (out / "measurements.md").write_text("\n".join(lines) + "\n")


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    board.fetch_fonts(out / "fonts")
    face = fetch_face(out / "fonts")
    text, heading, _, _ = next(iter(board.PAIRINGS.values()))
    # round 1's pages and measurements read its module's PALETTES, which round 1 keeps
    # as its record: palette -> theme -> role -> color, here tune.py's
    board.PALETTES = {}
    for line in (HERE / "tuned.jsonl").read_text().splitlines():
        record = json.loads(line)
        board.PALETTES.setdefault(record["name"], {})[record["theme"]] = record["colors"]
    measured = board.palettes_page(out, text, heading)
    wordmarks_page(out, face, next(iter(board.PALETTES)))
    write_measurements(out, measured)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
