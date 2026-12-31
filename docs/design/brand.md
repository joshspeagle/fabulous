# fabulous: identity and documentation brief

Status: the identity of §6 is Josh's choice from two rounds of rendered options
(DECISIONS #13, #40; `notes/experiments/2026-12-06-identity-board/` and
`2026-12-06-identity-board-2/`).
The design is fabulous's own and is not borrowed from Josh's other packages (DECISIONS
#11). Sections 1 to 5 are the brief that the board rendered.

## 1. Name and voice

* **fabulous**, from **F**requentist **a**nd **B**ayes, written in lower case in prose
  and code. The pun is welcome; the guarantee is serious. The voice is a precise
  statistician who enjoys their work: plain claims, exact terms, no hype.
* Tagline candidates:
  1. *Bayesian power, frequentist guarantees.*
  2. *Confidence sets you can trust, from models you already have.*
  3. *Valid at every θ.*
  4. *Calibrate any inference model.*

## 2. Meaning of color

The identity has two semantic colors and never uses them for anything else:

* **Bayes** (the model): posterior densities, credible regions, the statistic.
* **Frequentist** (the calibration): confidence sets, critical values, coverage.

Plus a neutral for the nominal level (a reference line, never a data series) and one
alert color for under-coverage. Where the two meet, a set built from a posterior, the
figure shows both. Every palette is checked for WCAG contrast in light and dark themes
and for separation under the common color-vision deficiencies.

## 3. Mark directions for the board

Each direction is rendered at three sizes, light and dark, with a word mark, before Josh
chooses.

* **A. The belt.** The Neyman confidence belt: a band rising across the (θ, x) plane,
  cut by one horizontal line at the observed x whose shadow on the θ axis is the
  confidence set. The most literal picture of the method; geometric and calm.
* **B. f + b.** A monogram in which the stem and arms of the *f* are interval bars
  (frequentist) and the bowl of the *b* is a density curve (Bayes), sharing one stem.
  Says the name and the bargain at once.
* **C. The sparkle.** A four-point star whose arms are error bars of equal length, a
  wink at "fabulous" and at coverage holding in every direction. The most playful; works
  best as a favicon.
* **D. Level sets.** Nested contours of a posterior (Bayes color) with one contour
  redrawn as the calibrated set (frequentist color), offset where calibration moved it.
  Shows what the package does to a posterior.

## 4. Typography and figures

* A humanist sans for text, a monospace with clear Greek for code (θ must render in
  code blocks), chosen on the board.
* Figures come from scripts (`docs/_scripts/figures.py`) run on the package's own
  results, in the identity's matplotlib style, light and dark, with a caption and alt
  text. Every coverage plot shows the nominal level and its Monte Carlo uncertainty.

## 5. Documentation structure

The site teaches the method, not only the API. Sections:

| Section | Contents |
|---|---|
| Start | what fabulous is (the conformal analogy), install, a five-minute quickstart from a trained `sbi` posterior to sets and a coverage report |
| Concepts | the Neyman construction (the belt schematic), statistics, calibration (critical values and p-values), local versus average coverage, power, nuisance parameters, prior shift; each with a schematic |
| Tutorials | executed notebooks: Gaussian mean (exact answer), on-off counting with a nuisance, a mixture with a flow posterior, Waldo from a regressor, diagnosing a credible region |
| Gallery | short scripts with one figure each, from the science cases (gamma rays, stellar parameters, particle physics) |
| How-to guides | wrap your model, choose a calibrator, size the calibration budget, handle nuisances, go beyond a grid |
| Theory | the mathematics in one notation, with the guarantees and their conditions stated exactly, and references |
| Reference | the API (autosummary, searchable), changelog, citing, contributing |

Schematic figures planned for Concepts: the confidence belt; the three-branch pipeline
(statistic, calibration, inversion, with diagnostics alongside); critical value as a
function of θ over a cloud of calibration statistics; local versus marginal coverage on
one parameter axis; a credible region beside the calibrated set from the same posterior.

## 6. The identity in use

Mark B as the square icon (the favicon), the rose and indigo palette (Bayes rose,
frequentist indigo), Source Sans 3 for text with JetBrains Mono for code, tagline 1,
*Bayesian power, frequentist guarantees*, and word mark W3 for the site's title, with W1
where space is short (`notes/experiments/2026-12-06-identity-board-2/`). The colors of
each theme and the fill opacity are in `src/fabulous/_brand.py`, by role: background,
ink (text), muted (ticks and secondary text), code background, nominal level, Bayes,
frequentist, alert (under-coverage) and other (a third series, such as a third method in
`compare`).
`fab.plot.style` builds the matplotlib style from them, and `docs/_scripts/brand.py`
writes the CSS tokens, with the fonts, and the mark of each theme (DECISIONS #37).

Drawing rules:

* Each role keeps its color of §2: the Bayes color for posteriors, credible regions and
  statistics; the frequentist color for sets, critical values and coverage; the alert
  for under-coverage; the nominal color for the nominal level, as a dashed line, with its
  Monte Carlo uncertainty as thin lines of the same color, never as a fill. They are solid for
  the first band of an axis and in another style for each further one (DECISIONS #233).
* A map of coverage runs from the alert, for under-coverage, through the nominal color at an
  opacity of 0.6 at the nominal level to the frequentist color, on a scale fixed by that level.
  Each of its colors has a contrast of at least 3:1 (DECISIONS #112).
* A region or band is a translucent fill of its color (`FILL`), outlined by a solid line
  of the same color, which carries its contrast. The alert is solid, except in a map of
  coverage and in the ranges that `fit` flagged on a plot of critical values.
* Every solid color is legible against its background, as text or, for the alert and
  the other color, which are never text, as a graphic; the roles as drawn, every color
  of the style's cycle among them, stay apart with each common color-vision deficiency;
  `tests/test_brand.py` checks both against the bounds of DECISIONS #37 and #40.
