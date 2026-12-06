# Identity board, round 2 (issue #62)

Round 1 (`../2026-12-06-identity-board/`, issue #51) settled the mark (B, f + b), the
type pairing (Source Sans 3 with JetBrains Mono) and the tagline (*Bayesian power,
frequentist guarantees*). Josh asked for a second round on two points: a palette from
the rose and slate family, perhaps rotated, with no brown in the light theme, and a word
mark in the palette that says something about calibration rather than plain text.

The docstrings of `tune.py` and `board2.py` state the design; round 1's `board.py`
defines each measurement. The pages and `results/measurements.md` were rendered at the
commit that last changed `results/` (`git log -1 -- results`), with Python 3.13.18,
matplotlib 3.11.2 and colorspacious 1.1.2, by `python tune.py > tuned.jsonl` and then
`python board2.py results`, which fetches the fonts into `results/fonts` (not tracked).

* `results/palettes.png`: four palettes in both themes, with round 1's sample figure and
  its color-vision simulations.
* `results/wordmarks.png`: four word marks (W1 to W4) and two lockups with mark B (L1,
  L2), in both themes, in the first palette.
* `results/measurements.md`: contrast and separation of each palette.

## The palettes

Each palette keeps two fixed CIECAM02 hues, rose (6°) and slate (238°) or indigo
(273°), in both orders of the Bayes and frequentist roles. `tune.py` chose lightness
and chroma for each, and the alert's hue, to maximize the worst separation, with
chroma at least 45 so that nothing turns brown or gray.

| Palette (Bayes and frequentist) | Light | Dark | Worst ΔE, light | Worst ΔE, dark |
|---|---|---|---|---|
| rose and slate | #9C425B, #2A75A3 | #FA8EA8, #63A7D8 | 6.4 | 6.0 |
| slate and rose | #2A75A3, #9C425B | #63A7D8, #FA8EA8 | 6.4 | 6.0 |
| indigo and rose | #5657A1, #A13D5A | #9397E4, #FA8EA8 | 6.5 | 6.0 |
| rose and indigo | #A13D5A, #5259A1 | #FA8EA8, #9099E4 | 6.5 | 6.0 |

The alert is coral in both themes (#C2664F light, #DF7D64 dark), the hue of 35° that
separated best of the three tried.

## What the measurements show

* Every solid Bayes and frequentist color reaches 4.5:1 against its background, so each
  can serve as text.
* The alert reaches 3.8:1 in the light theme and 6.2:1 in the dark one. Below 4.5:1 it
  is a graphic, not text (WCAG 2.1 SC 1.4.11 asks 3:1 of graphics). Round 1 held it to
  4.5:1, and at that contrast every orange or red of enough chroma on a light
  background turns brown, which Josh ruled out. The plots draw it as a marker and a
  ring, never as text.
* **No rose palette reaches the separation that `tests/test_brand.py` requires.** The
  worst cases fall at ΔE 6.0 to 6.5, against the bound of 8.0 that the current indigo
  and amber palette meets (8.9). They are always the rose region against the gray
  nominal band, under protanopia or deuteranopia: those deficiencies collapse red
  toward the gray axis, and a rose at FILL = 0.3 over a light background is a pale
  pink close to the band's pale gray. Indigo and amber escapes this because blue and
  orange is the axis the common deficiencies preserve. Rotating the hues does not help:
  the four palettes reach the same ceiling, because each holds a rose.
* ΔE 6 in CAM02-UCS is still several times the just-noticeable difference (about 1),
  and every region is outlined in its solid color, which keeps each region legible
  where its fill alone would be faint. The bound of 8.0 was set from round 1's best
  palette, not from a perceptual threshold, so lowering it to 6.0 serves the same goal
  (two drawn roles never look alike to a reader with a common color-vision deficiency)
  with a smaller margin.

## The word marks

* **W1, two inks:** the f in the frequentist color and the b in the Bayes color, the rest
  in ink. Mark B in letters; legible at any size.
* **W2, the error-bar f:** the f's crossbar drawn as a capped error bar at the
  x-height, round 1's cap motif.
* **W3, posterior and set:** a Bayes density rises under the word and a capped
  frequentist interval sits beneath it, the bargain of the tagline in one figure.
* **W4, the set holds "fab":** a translucent frequentist band with capped edges around
  the first three letters.
* **L1 and L2:** mark B beside W1, and above W3.

## Recommendation (the default of Q-14)

* **Rose and slate:** Bayes rose, frequentist slate. It is the family Josh named, and in
  this order the confidence sets, which the plots draw in the first color of the cycle,
  are slate, a sober color for a guarantee, while the posterior is the warm one. Adopting
  it lowers the test's separation bound from 8.0 to 6.0 for the reasons above, and the
  alert's contrast floor from 4.5 to 3.0.
* **W3 with mark B (L2)** for the site's header and the README, and **W1** wherever the
  word mark is small (a favicon keeps mark B alone).
