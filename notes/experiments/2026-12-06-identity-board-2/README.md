# Identity board, round 2 (issue #62)

Round 1 (`../2026-12-06-identity-board/`, issue #51) settled the mark (B, f + b), the
type pairing (Source Sans 3 with JetBrains Mono) and the tagline (*Bayesian power,
frequentist guarantees*). Josh asked for a second round on two points: a palette from
the rose and slate family, perhaps rotated, with no brown in the light theme, and a word
mark in the palette that says something about calibration rather than plain text.

The docstring of `tune.py` states how the palettes were chosen, and that of `board2.py`
what the pages show; round 1's `board.py` defines each measurement. The pages and
`results/measurements.md` were rendered at the commit that last changed `results/`
(`git log -1 -- results`), with Python 3.13.18, matplotlib 3.11.2 and colorspacious
1.1.2, by `python tune.py > tuned.jsonl` and then `python board2.py results`, which
fetches the fonts into `results/fonts` (not tracked).

* `results/palettes.png`: four palettes in both themes, with round 1's sample figure and
  its color-vision simulations.
* `results/wordmarks.png`: four word marks (W1 to W4) and two lockups with mark B (L1,
  L2), in both themes, in the first palette.
* `results/measurements.md`: the colors, their contrast and their separation.

## The palettes

Two pairs of hues, rose (6°) with slate (238°) and rose with indigo (273°), each in both
orders of the Bayes and frequentist roles, so four palettes. `tune.py` places lightness
and chroma by the leximin order of all separations, not by the worst one alone, which
left the roles that do not set the worst case wherever a tie fell.

* The search pushes chroma up, so "slate" came out a clear blue (#1176AB light, #43B6FE
  dark) rather than a gray-blue, and rose and indigo came out vivid in the light theme
  (#D80F65 and #583BF5). A calmer version of either costs separation.
* The bounds that bind: the dark rose sits on the chroma floor (45) and the light indigo
  on the lightest end of its window (J = 30).
* The alert is red-orange in the dark theme (#FE613E). In the light theme it is orange
  with rose and slate (#E27316) and a muted orange with rose and indigo (#C97A3F), which
  may read as brown; with rose and indigo, #E27316 gives the same four smallest
  separations (7.40, 9.18, 9.34 and 11.66), so it can replace #C97A3F at no cost to the
  worst cases. Amber was tried and dropped: at 3:1 on the light background it is
  mustard, and it separated no better.

## What the measurements show

* Every solid Bayes and frequentist color reaches 4.5:1 against its background, so each
  can serve as text. The alert reaches 3.0:1 or more in the light theme and 5.97:1 in
  the dark one: a graphic's contrast, not text's (WCAG 2.1 SC 1.4.11 asks 3:1 of
  graphics), since at 4.5:1 every orange or red of this chroma on the light background
  is brown, which Josh ruled out. The plots never draw the alert as text.
* **Under round 1's measurement, no rose palette reaches the separation that
  `tests/test_brand.py` requires.** The worst cases are ΔE 6.54 (rose and slate, light),
  7.40 (rose and indigo, light) and 5.98 (every dark palette), against the bound of 8.0
  that indigo and amber meets (9.0 light, 8.89 dark). The worst case is the rose region
  against the nominal band, under protanopia or deuteranopia, which pull red toward gray:
  a pale pink fill next to a pale gray one.
* **No plot draws a nominal band.** `brand.md`'s drawing rules allow one, at half the
  fill's opacity, but `fab.plot` draws the nominal level only as a dashed line. Measured
  without the band, the worst cases are 9.18 (light) and 9.43 (dark) for rose and indigo,
  both above 8.0, and 6.54 and 9.67 for rose and slate, whose light theme is then limited
  by the solid rose line against the solid gray nominal line under protanopia.
* The bound of 8.0 has no perceptual derivation: it is round 1's best palette rounded
  down (DECISIONS #37d). Perceived difference depends on the size and shape of the marks
  (Szafir 2017, "Modeling Color Difference for Visualization Design"), so no single
  CAM02-UCS distance is the threshold for every pair a figure draws. Read as a guard
  against a palette that separates worse than the adopted one, it is still useful.
* `compare` draws its fourth method in the alert color, as a translucent region in two
  dimensions, against the rule that the alert is always solid; no measurement covers an
  alert region. This is a defect of `fab.plot` (#52), recorded as its own issue.

## The word marks

* **W1, two inks:** the f in the frequentist color and the b in the Bayes color, the rest
  in ink. Mark B in letters; legible at any size.
* **W2, the error-bar f:** the f's crossbar drawn as a capped error bar at the
  x-height.
* **W3, posterior and set:** a Bayes density rises under the word and a capped
  frequentist interval sits beneath it, the bargain of the tagline in one figure.
* **W4, the set holds "fab":** a translucent frequentist band with capped edges around
  the first three letters.
* **L1 and L2:** mark B beside W1, and above W3.

## Recommendation (the recommendation of Q-14)

* **Rose and indigo** (Bayes rose, frequentist indigo), and **remove the nominal band**
  from the drawing rules and the test, since nothing draws it: the palette then meets
  the bound of 8.0 unchanged, so no number is lowered. It keeps Josh's rose and adds the
  indigo he welcomed. The confidence sets, drawn in the first color of the cycle, are
  indigo; the posterior is rose. If the light theme is too vivid, a calmer one can be
  tuned with a cap on chroma, at a cost in separation that the board would measure.
* If Josh prefers rose and slate: its light theme reaches 6.54 even without the band, so
  the bound would fall to 6.5, kept as a guard against regression, not as a perceptual
  threshold.
* **W3 with mark B (L2)** for the site's header and the README, and **W1** wherever the
  word mark is small (a favicon keeps mark B alone).
