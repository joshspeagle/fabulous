"""Tune the round 2 palettes (issue #62): lightness and chroma at fixed hues.

For each palette and theme, coordinate ascent over the CIECAM02 lightness J (in steps of
2.5, within a window per theme and role) and chroma C (45 to 90, in steps of 5) of each
role, and over the alert's hue among ALERT_HUES, keeps the colors with the largest
worst-case separation of round 1's measurement (board.measure), subject to contrast with
the background: 4.5:1 for the Bayes and frequentist colors, which may be text, and 3:1
for the alert, a graphic (WCAG 2.1 SC 1.4.11). The floor on chroma keeps the colors from
turning brown or gray, which maximizing separation alone does. Three passes.

Run: python tune.py > tuned.jsonl
"""

import importlib
import itertools
import json
import pathlib
import sys

import colorspacious
import numpy as np

# round 1's board, whose measurements these palettes are tuned for
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "2026-12-06-identity-board"))
board = importlib.import_module("board")

# CIECAM02 hues: rose 6°, slate 238°, indigo 273° (round 1's colors' hues)
CONCEPTS = {
    "rose and slate": {"bayes": 6, "frequentist": 238},
    "slate and rose": {"bayes": 238, "frequentist": 6},
    "indigo and rose": {"bayes": 273, "frequentist": 6},
    "rose and indigo": {"bayes": 6, "frequentist": 270},
}
ALERT_HUES = (35, 55, 80)
WINDOW = {
    "light": {"bayes": (30, 60), "frequentist": (30, 60), "alert": (45, 66)},
    "dark": {"bayes": (55, 82), "frequentist": (55, 82), "alert": (55, 82)},
}
FLOOR = {"bayes": 4.5, "frequentist": 4.5, "alert": 3.0}


def hexof(rgb):
    return "#" + "".join(f"{round(float(v) * 255):02X}" for v in rgb)


def jch(lightness, chroma, hue):
    rgb = colorspacious.cspace_convert([lightness, chroma, hue], "JCh", "sRGB1")
    inside = (rgb >= -1e-4).all() and (rgb <= 1 + 1e-4).all()
    return np.clip(rgb, 0, 1) if inside else None


def worst(c):
    m = board.measure(c)
    return min(v[0] for v in m["separation"].values()), m


def tune(theme, hues):
    base = dict(board.THEMES[theme])
    picks = {r: jch(WINDOW[theme][r][0] + 10, 45, hues[r][0]) for r in hues}
    for _ in range(3):
        for role in hues:
            best = None
            grid = itertools.product(
                hues[role], np.arange(*WINDOW[theme][role], 2.5), np.arange(45, 95, 5)
            )
            for hue, lightness, chroma in grid:
                rgb = jch(lightness, chroma, hue)
                if rgb is None or board.contrast(rgb, base["background"]) < FLOOR[role]:
                    continue
                c = base | {r: hexof(v) for r, v in (picks | {role: rgb}).items()}
                score, _ = worst(c)
                if best is None or score > best[0]:
                    best = (score, rgb)
            picks[role] = best[1]
    c = base | {r: hexof(v) for r, v in picks.items()}
    return c, worst(c)


def main():
    for name, concept in CONCEPTS.items():
        hues = {role: [hue] for role, hue in concept.items()} | {"alert": list(ALERT_HUES)}
        for theme in board.THEMES:
            c, (score, m) = tune(theme, hues)
            where = [f"{k}: {a} / {b}" for k, (d, (a, b)) in m["separation"].items() if d == score]
            colors = {role: c[role] for role in hues}
            record = {"name": name, "theme": theme, "colors": colors, "worst": score}
            print(json.dumps(record | {"where": where}), flush=True)


if __name__ == "__main__":
    main()
