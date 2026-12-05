# Open questions for Josh

Each item has the default that work proceeds on until Josh answers. The `[Q-n]` marks in
`docs/design/vision.md` point here.

- [ ] **Q-1. Does fabulous train models?** Upstream `lf2i` trains inside each statistic
  (`estimate`), which ties it to `sbi`'s trainer interface (inventory D-13).
  Default: no. Statistics take *trained* models through small protocols and adapters;
  a convenience that trains an `sbi` model may live in an optional extra later.
- [ ] **Q-2. Names.** `fabulous` is taken on PyPI and as an import name (D-08).
  Default: distribution `fabulous-sbi`, import `fabulous`, so `import fabulous as fab`
  reads as the brand. Alternatives: `fabulous-inference`; a distinct import name such as
  `fabinf`. Free on PyPI as of 2026-12-05: `fabulous-sbi`, `fabulous-inference`,
  `fab-inference`, `pyfabulous`.
- [ ] **Q-3. Dependency floor.** Default: Python 3.10+; core needs NumPy, SciPy,
  scikit-learn and matplotlib; extras `torch` (neural calibrators, PyTorch inputs),
  `sbi`, `catboost`, `docs`, `dev`. The default calibrator must then be scikit-learn or
  NumPy (for example histogram gradient boosting with quantile or monotone loss), which
  the spec's benchmarks confirm or overturn.
- [ ] **Q-4. Relationship to upstream `lf2i`.** Default: a hard fork with full
  attribution (authors, papers, license), seeded by merging upstream 0.4.2 once at the
  start of Phase 2 so the golden reference includes its features; no further syncing.
  Contributing back is Josh's call with the Lee group.
- [ ] **Q-5. Compatibility.** Default: a clean break to a new API at 0.5 (or 1.0), with a
  migration guide (old usage, new usage), golden-output tests against `lf2i` 0.4.2 for
  every shared computation, and no deprecation shims.
- [ ] **Q-6. Calibrators in v1.** Default: quantile regression (critical values),
  monotone amortized p-values (FreB), split conformal (baseline), and a partition
  (tree) conformal calibrator in the spirit of TRUST if the Phase 1 survey confirms it is
  simple to state; everything else is research track.
- [ ] **Q-7. Documentation stack.** Default: telescopic's stack (Sphinx, MyST-NB
  notebooks executed at build, numpydoc, a custom theme from `brand.py`, GitHub Pages,
  generated figures checked in CI). Alternative: GSPICE's Astro Starlight with
  interactive explainers.
- [ ] **Q-8. Trackers.** You asked for short-, medium- and long-term trackers; your recent
  repositories ban hand-maintained status files. Default: the long term lives in
  `docs/design/roadmap.md` (phases and horizons, changed only by decision); the medium
  term is one GitHub tracking issue per phase with epics as sub-issues and a State
  table; the short term is that issue's open sub-issues and its dated session log
  comments. This needs issues enabled on the repository (D-07).
- [ ] **Q-9. Visual identity.** Default: none chosen until you pick from the board that
  Phase 5 produces from `docs/design/brand.md`; the brief there lists four directions.
- [ ] **Q-10. Your review load.** Default, as in telescopic: you review only pull
  requests that change the public API or fundamentally alter behavior, and rule on the
  spec, the identity and research directions that would enter the API.
