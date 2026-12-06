# Identity board (milestone 5.1, issue #51)

The options of `docs/design/brand.md`, rendered for Josh to choose from (DECISIONS #13).
`board.py` states the design; its docstring says what each page shows and how each number
is measured. Rendered on commit 469199f with Python 3.13.18, matplotlib 3.11.2 and
colorspacious 1.1.2 by `python board.py results`, which fetches the fonts from Google
Fonts into `results/fonts` (not tracked).

* `results/marks.png`: the four mark directions (A. the belt, B. f + b, C. the sparkle,
  D. level sets) at 16, 64 and 256 px, light and dark, with the word mark and the
  tagline candidates, in the first palette.
* `results/palettes.png` and `palettes.json`: three palettes in both themes, with a sample
  figure and the colors as seen with each color-vision deficiency.
* `results/type.png` and `type.json`: three type pairings and the notation glyphs each
  font lacks.

## Measurements

Contrast is against the theme's background (light `#FBFAF7`, dark `#15171C`), by the WCAG
2.1 formula. WCAG 2.1 asks 3:1 of graphical objects (SC 1.4.11) and 4.5:1 of text (SC
1.4.3). Every color reaches 4.5:1 in its theme (the lowest is plum and teal's light alert, at
4.51), so each can also serve as text.

The separation is the smallest CAM02-UCS distance between any two of the four colors
(Bayes, frequentist, nominal, alert), with normal vision and with each deficiency
simulated at full severity. ΔE ≈ 1 is about one just-noticeable difference. No pass mark
is set: the numbers compare the palettes, and 5.2 sets the check of the chosen one.

| Palette | Theme | Contrast (B, F, N, A) | Normal | Protanopia | Deuteranopia | Tritanopia |
|---|---|---|---|---|---|---|
| indigo and amber | light | 6.61, 4.95, 9.66, 8.78 | 21.6 | 20.4 | 16.1 | 15.5 |
| indigo and amber | dark | 7.77, 8.96, 11.24, 6.19 | 25.5 | 21.4 | 17.2 | 16.2 |
| plum and teal | light | 6.57, 5.23, 9.66, 4.51 | 25.1 | 18.3 | 15.2 | 22.8 |
| plum and teal | dark | 7.89, 7.32, 11.24, 8.2 | 25.2 | 14.6 | 15.8 | 13.2 |
| rose and slate | light | 4.65, 6.12, 9.66, 5.17 | 19.9 | 13.3 | 18.0 | 19.6 |
| rose and slate | dark | 5.72, 8.35, 11.24, 10.35 | 20.5 | 15.7 | 19.4 | 21.7 |

The palettes were tuned on these measurements before the board was rendered: the first
drafts had a nominal gray that deuteranopia confused with teal (ΔE 3.7) and protanopia
with a light rose (ΔE 2.0), and an amber at 4.48:1. The nominal is now near the ink in
both themes, and drawn dashed as well.

Notation glyphs (ruff's allowed confusables and ∈) that each font lacks: Source Sans 3
and Source Code Pro lack ∣ (divides) and ∈; Fira Sans lacks ∣, ′ and ∈, and Fira Code ∣
and ′; Alegreya Sans lacks ∣ and ∈; JetBrains Mono has them all. Atkinson Hyperlegible,
first considered, has no Greek and was dropped.

## Recommendation (the default of Q-14)

* **Mark B (f + b).** It says the name and the bargain in one figure, both semantic colors
  appear in it, and it stays legible at 16 px, where the belt (A) does not.
* **Indigo and amber.** Its worst separation under any deficiency (15.5) is the highest of
  the three, as expected of the blue and orange axis that the common deficiencies
  preserve.
* **Source Sans 3 for text with JetBrains Mono for code.** JetBrains Mono is the only
  monospace with all of the notation; the text font is the most neutral of the three and
  has every glyph prose needs but ∣, which the docs can write as |.
* **Tagline 1**, *Bayesian power, frequentist guarantees*: it states what the package
  trades and keeps.
