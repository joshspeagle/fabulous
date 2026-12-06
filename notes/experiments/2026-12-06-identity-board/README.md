# Identity board (milestone 5.1, issue #51)

The options of `docs/design/brand.md`, rendered for Josh to choose from (DECISIONS #13).
The docstring of `board.py` states the design and how each number is measured. The pages
and `results/measurements.md` were rendered on commit 469199f with Python 3.13.18,
matplotlib 3.11.2 and colorspacious 1.1.2, by `python board.py results`, which fetches
the fonts from Google Fonts into `results/fonts` (not tracked).

* `results/marks.png`: the four marks at 16, 64 and 256 px, light and dark.
* `results/palettes.png`: three palettes in both themes, with a sample figure and the
  colors as seen with each color-vision deficiency.
* `results/type.png`: four type pairings and the taglines.
* `results/measurements.md`: contrast, separation and missing glyphs.

## What the measurements show

* Every solid color reaches 4.5:1 against its background, so each can also serve as
  text. The translucent Bayes region reaches 1.5 to 1.8:1; it is always bounded by a
  solid Bayes line, which carries it.
* Indigo and amber keeps the largest worst-case separation under a color-vision
  deficiency (15.5, between frequentist and alert under tritanopia, light theme), as
  expected of the blue and orange axis that the common deficiencies preserve.
* Only JetBrains Mono has all of the notation. Every text font lacks ∣ (divides), which
  the docs can write as |.

The palettes were tuned on these measurements before the board was rendered, and the
alert is drawn solid: as a translucent fill it fell below 3:1, and in the dark theme
came within ΔE 6.8 of the Bayes region under protanopia.

## Recommendation (the default of Q-14)

* **Mark B (f + b).** It says the name and the bargain in one figure, both semantic colors
  appear in it, and it stays legible at 16 px, where the belt (A) does not.
* **Indigo and amber**, for its separation.
* **Source Sans 3 with JetBrains Mono**, the first pairing: the only monospace with all of
  the notation, beside the most neutral of the text faces.
* **Tagline 1**, *Bayesian power, frequentist guarantees*: it states what the package
  trades and keeps.
