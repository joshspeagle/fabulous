"""Tune the round 2 palettes (issue #62): lightness and chroma at fixed hues.

For each pair of hues and each theme, coordinate ascent over the CIECAM02 lightness J and
chroma C of each role, and over the alert's hue, keeps the colors whose separations are
largest in the leximin order: the sorted CAM02-UCS distances of every pair of drawn roles
under every color vision of round 1's measurement (board.DRAWN, board.VISION) are compared
from the smallest up, so that the roles that do not set the worst case are still placed
apart rather than left wherever a tie leaves them. Each candidate must meet the contrast
floors of DECISIONS #37d against the background: 4.5:1 for the Bayes and frequentist
colors, which may be text, and 3:1 for the alert, a graphic (WCAG 2.1 SC 1.4.11), since
at 4.5:1 every orange or red of this chroma on the light background is brown.

The search bounds are a judgment, not a derivation; README.md says which bind:

* CHROMA, at least 45: with no floor the search turns every color brown or gray, which
  Josh ruled out; 45 was set by eye on that run's colors.
* WINDOW, the lightness of each role: dark enough in the light theme, and light enough
  in the dark one, to meet the contrast floors, and short of near-black and near-white.
* ALERT_HUES: coral and orange, the warm hues between rose (6°) and the yellows. Amber
  (80°) was tried and dropped: at 3:1 on the light background it is mustard, of the
  brown family Josh ruled out, and it raised no separation.
* Steps of 2.5 in J and 5 in C, a resolution set by the run time.

Each palette is tuned once and written in both orders of its two roles, since the
measurement is symmetric in them. Passes repeat until one changes nothing.

Run: python tune.py > tuned.jsonl
"""

import importlib
import itertools
import json
import pathlib
import sys

import colorspacious
import numpy as np
from matplotlib.colors import to_hex

# round 1's board, whose measurements these palettes are tuned for
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "2026-12-06-identity-board"))
board = importlib.import_module("board")

# CIECAM02 hues of round 1's rose, indigo and slate, the first Bayes as written; the
# first pair is the board's recommendation, in which board2.py draws the word marks
PAIRS = {("rose", "indigo"): (6, 273), ("rose", "slate"): (6, 238)}
ALERT_HUES = (35, 55)
CHROMA = np.arange(45, 95, 5)
WINDOW = {
    "light": {"bayes": (30, 60), "frequentist": (30, 60), "alert": (45, 66)},
    "dark": {"bayes": (55, 82), "frequentist": (55, 82), "alert": (55, 82)},
}
FLOOR = {"bayes": 4.5, "frequentist": 4.5, "alert": 3.0}


def jch(lightness, chroma, hue):
    rgb = colorspacious.cspace_convert([lightness, chroma, hue], "JCh", "sRGB1")
    inside = (rgb >= -1e-4).all() and (rgb <= 1 + 1e-4).all()
    return np.clip(rgb, 0, 1) if inside else None


def separations(c):
    # every distance of round 1's measurement, unrounded, smallest first
    shown = {name: board.drawn(c, name) for name in board.DRAWN}
    pairs = [
        (a, b)
        for a, b in itertools.combinations(board.DRAWN, 2)
        if board.DRAWN[a][0] != board.DRAWN[b][0]
    ]
    return sorted(
        float(
            colorspacious.deltaE(
                board.seen(shown[a], vision), board.seen(shown[b], vision), input_space="sRGB1"
            )
        )
        for vision in board.VISION
        for a, b in pairs
    )


def candidates(theme, role, hues):
    background = board.THEMES[theme]["background"]
    grid = itertools.product(hues, np.arange(*WINDOW[theme][role], 2.5), CHROMA)
    found = (jch(lightness, chroma, hue) for hue, lightness, chroma in grid)
    return [
        to_hex(rgb).upper()
        for rgb in found
        if rgb is not None and board.contrast(rgb, background) >= FLOOR[role]
    ]


def tune(theme, hues):
    options = {role: candidates(theme, role, h) for role, h in hues.items()}
    picks = {role: found[0] for role, found in options.items()}
    while True:
        before = dict(picks)
        for role, found in options.items():
            picks[role] = max(
                found, key=lambda color: separations(board.THEMES[theme] | picks | {role: color})
            )
        if picks == before:
            return picks


def main():
    for (first, second), (bayes, frequentist) in PAIRS.items():
        hues = {"bayes": [bayes], "frequentist": [frequentist], "alert": list(ALERT_HUES)}
        for theme in board.THEMES:
            picks = tune(theme, hues)
            swapped = picks | {"bayes": picks["frequentist"], "frequentist": picks["bayes"]}
            for name, colors in (
                (f"{first} and {second}", picks),
                (f"{second} and {first}", swapped),
            ):
                print(json.dumps({"name": name, "theme": theme, "colors": colors}), flush=True)


if __name__ == "__main__":
    main()
