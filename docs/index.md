# fabulous

```{raw} html
<div class="fab-hero">
  <img class="only-light" src="_static/brand/mark-light.svg" alt="">
  <img class="only-dark" src="_static/brand/mark-dark.svg" alt="">
  <p>Bayesian power, frequentist guarantees.</p>
</div>
```

```{include} ../README.md
:start-after: "<!-- the site's landing page includes the README from here -->"
:end-before: "## What it does"
```

```{include} ../README.md
:start-after: "## What it does"
:end-before: "## Quickstart"
```

```{fab-figure} credible-and-set
:alt: A posterior density for one observation x = 2.5, with the 90% credible interval beneath it, and below that a 90% confidence set that is wider and extends past the observation, which is marked by a dotted vertical line.

For one observation x = 2.5 (dotted line) of a Gaussian mean, the posterior, its 90%
credible interval, and the 90% confidence set that fabulous calibrates from the same
posterior: the credible interval is pulled toward the prior's center, and the set is
placed so that it covers whatever the true θ is ({doc}`concepts/coverage`).
```

## Quickstart

```{include} ../README.md
:start-after: "## Quickstart"
:end-before: "## Design and progress"
:heading-offset: 1
```

## Credit

fabulous builds on `lf2i` and the articles of Lee's group at Carnegie Mellon; see
[Citing](reference/citing.md).

```{toctree}
:hidden:

concepts/index
tutorials/index
gallery/index
how-to/index
theory
reference/index
```
