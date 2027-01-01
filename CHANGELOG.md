# Changelog

All notable changes to fabulous. The format follows Keep a Changelog, and versions follow
semantic versioning.

<!-- towncrier release notes start -->

## 0.8.0 - 2027-01-01

An alpha. `sample_sets` describes confidence sets of four or more parameters without a grid,
`diagnose` gives every diagnostic of a calibrator in one call, and a test says whether local coverage
is below nominal. Results become tables and files. Critical values, p-values and sets are those of
0.7.0, apart from the cases under Changed and Fixed. See
[Upgrade to a new version](https://joshspeagle.com/fabulous/reference/upgrading.html).

### Added

- `Calibrator.sample_sets(x)` gives the volumes, intervals and members of confidence sets without a grid, for four or more parameters. It draws points in an ellipsoid around each set until the volume has a relative standard error of 2%, or the one asked for as `error`. The result is a `SampledSets`, with `contains`, `plot`, `to_frame` and `save`, which `fabulous.coverage`, `expected_coverage`, `power` and the exact diagnostics take as they take `ConfidenceSets`. The new `SamplingWarning` says when a set was not found, may be cut off, or has a larger error. (#106)
- `fab.diagnose(calibrator, theta, x)` gives the coverage, expected coverage, critical values and, with a grid, expected volume of a calibrator's sets in one `Diagnosis`, with one summary and one figure, without evaluating the statistic at the pairs again for each. (#232)
- `CoverageReport.pvalue()` tests that local coverage is at least nominal at every θ. It rejects a valid method at most as often as its level, at any number of pairs and in any number of parameters, and `summary()` gives the p-value. (#232)
- `Calibrator.score(theta, x)` gives the negative pinball loss of the critical values on held-out pairs. With it, scikit-learn's `GridSearchCV` and `learning_curve` compare calibration learners and budgets without a `scoring` function. A new guide shows both. (#234)
- `to_frame()` gives confidence sets, p-values and the coverage and power reports as a pandas data frame, and `to_xarray()` gives sets and p-values as an xarray array, with the names of the parameters. `save(path)` writes each of these results to a NumPy file without the calibrator, and `fab.load(path)` reads it without running code from it. In a notebook each result shows a small table. (#231)
- `fab.plot.pvalues_at` draws the p-values at the true θ of held-out pairs against the uniform law, with a curve for each region of θ and a 95% band for all of them at once. It shows where in θ, and at which levels, a calibration is off. (#233)
- `fab.plot.expected_coverage` and `ExpectedCoverageReport.plot` take `difference=True`, which draws the coverage minus the nominal level with a 95% band about zero for all the levels at once. Several methods go on one axis with `ax=` and `label=`. (#233)
- `fab.plot.sets` and `ConfidenceSets.plot` take `subset=`, the parameters to draw by index or by name. (#233)
- `fab.plot.pairs` draws expected volume over one parameter, in a row of panels below the corner. It raised before. (#233)
- `ExpectedCoverageReport.band()` gives a 95% band that holds the expected coverage at all levels at once. (#232)
- `axes=` in `coverage`, `power` and `diagnose` takes a single parameter without a list, and the names of the parameters where the calibration or the grid of the sets has them. (#247)
- New guides compare the power of two methods and explain p-values. A page on the warnings says what each means for the sets, what to do, and how to silence it. (#246)
- A page of the site's gallery shows the plots of good and bad calibration, with what each means and what to do about it. (#233)

### Changed

- A grid without names takes the column names of the θ that the calibrator was fitted on, in `Calibrator.pvalues` and `Calibrator.confidence_sets`, so that the tables of sets and of reports have the same columns. Since the sets now have these names, `power_exact`, and `coverage_exact` with a function that returns sets, raise for θ with the names of the calibration in another order. (#247)
- A pair such as `(-4, 4)` in place of a grid gives a `GridWarning`, since it is read as two values of θ. This holds for the grids of sets, p-values and reports, `nuisance_grid`, the θ of `coverage_exact` and `power_exact`, the references of `BFF` and the grid of `hpd_indicators`. (#226)
- The band of a coverage report whose pairs are all covered, or none, is the exact 95% interval of the fraction over all pairs. (#226)
- `CoverageReport` raises an error for `bins` whose arrays do not agree in shape with each other or with `theta`. (#231)
- `axes=` with values that are not integers raises `ValueError` in place of `TypeError`. (#247)
- `fab.plot.power` draws the volume over two parameters in the green of `fab.plot.pairs`, since its color was that of high coverage. (#247)
- The documentation site shows the newest release at its root and `main` in `dev/`. A bar on each page links the two versions. (#246)

### Fixed

- A coverage or power report raises an error when its grid has the name of a parameter other than the one that it is over. In 0.7.0 the report was labeled with the wrong parameter. (#247)
- A p-value equal to α is rejected at every level. At a few levels, such as 2/3, it was accepted, against the critical values of `"marginal_conformal"` and `"partition"`. (#226)
- `Calibrator.fit` and `coverage_exact` in several threads no longer hide later warnings. They changed the warning filters of the whole process for a moment, and threads that overlapped could leave them changed. (#252)
- Independent θ in float32, as PyTorch priors draw them, no longer give a `DataReuseWarning` because some of their values repeat by chance. Float32 copies of the calibration θ now give it. (#226)
- A confidence level in float32 means the decimal it was typed as, so that `np.float32(0.9)` is the level 0.9. (#226)
- `Waldo` refuses an asymmetric covariance, and a PyTorch distribution of several parameters refuses θ of one column. (#226)
- `coverage_exact` and `power_exact` give the report the names of the nuisance columns of a data frame `theta`. The columns were named ν. (#252)
- `fab.plot.critical_values` given a search of scikit-learn, such as `GridSearchCV`, and a `Grid` given in the place of a level raise an error that says what to pass. (#247)
- A warning about a small share of the θ, such as that of crossed quantiles, says "fewer than 0.1%" in place of "0.0%". (#252)
- The guide on nuisance parameters advised a grid that misses a peak of the critical value narrower than its spacing. It now says to refine the grid until the largest critical value stops changing, and that a coarse grid lowers the coverage. (#110)


## 0.7.0 - 2026-12-30

An alpha. The default calibration with `levels` follows statistics whose scale varies strongly
over θ, `fit` warns where its own pairs contradict it, and wrong input raises where it gave wrong
sets before. The critical values of `"quantile"` and `"quantile_conformal"` change, and
calibrators pickled by 0.6.0 do not load. See
[Upgrade to 0.7.0](https://joshspeagle.com/fabulous/reference/upgrading.html).

### Added

- `coverage_exact` and `power_exact` take points (θ, ν) with nuisance parameters, as
  `theta_dim` says, and points in a `Grid`, whose names the report uses. `coverage_exact` also
  takes a fitted `Calibrator`, whose sets need no grid. (#79)
- `Calibrator.coverage(theta, x)` and `Calibrator.power(grid, theta, x)` report the local coverage
  and the expected volume of the calibrator's sets from held-out pairs in one call, at the level of
  the fit by default and with the calibration's names of the parameters.
  `Calibrator.pvalues_at(theta, x)` gives the p-value p̂(xᵢ; θᵢ) of each pair, without a grid. (#108)
- `fab.plot.critical_values` draws the learned critical value of a calibrator of one parameter
  over held-out statistics, with the ranges of θ that `fit` flagged. The plots of one parameter
  take `label=` and `color=`, so that several reports share an axis and a legend. `plot.sets`,
  `ConfidenceSets.plot` and `plot.compare` take `points=`, such as the true values, and `compare`
  takes `color=`, a mapping of method names to colors. (#112)
- The package ships its type information (`py.typed`), so type checkers read its
  annotations. (#190)
- `Calibrator.fit` and `fit_statistics` warn where the calibration pairs contradict the learned
  critical values or p-values: a `CalibrationWarning` names the range of θ, the share of its
  pairs outside their sets and the remedies. (#204)
- `fab.adapters.SbiLikelihood` gives an `sbi` likelihood network, from `NLE` or `MNLE`, to
  `ACORE` and `BFF`, with observations of one draw or of T independent draws at the same θ.
  `ACORE` and `BFF` also take the network as it is where θ and x differ in shape. (#205)
- A `Calibrator` records `n_features_in_`, `feature_names_in_` and `event_shape_`, and raises
  when x at inference has another `event_shape` than at `fit`, or when θ or x has other
  column names. A grid that has the name of a parameter must have them all in the order of `fit`. Such input gave wrong sets without a message before. (#206)
- `coverage` and `power` emit a `DiagnosticWarning` for fewer than 30 pairs, fewer than 39
  refits or points outside the held-out parameters, and `hpd_indicators` emits a `GridWarning`
  for a grid too coarse for its regions. (#207)
- `CoverageReport` and `PowerReport` take `names=`, which their summaries and plots show. The
  reports of `coverage` and `power` have the names of the `Grid` they are given, and `n_boot=0`
  gives a report without a band. (#207)
- A how-to guide on calibrating `sbi` likelihood and ratio networks: which statistic each takes,
  why the density of a posterior built from one gives longer sets, and what sequential training
  changes. (#216)

### Changed

- Rebuild the documentation around a runnable quickstart, task-based navigation, and
  explanations of local coverage and calibration. (#57)
- The documentation recommends `levels` for a calibration with two or more parameters. The lowest
  local coverage was higher with `"quantile"` than with `"pvalue"` for two parameters of interest,
  and on one of two examples with a nuisance parameter. (#104)
- The documentation names the training, calibration and test pairs in the same way on every page
  (`theta_train`, `theta_calibration`, `theta_test`), and a new concept page says which pairs each
  step may read and measures the effect of reuse. The quickstart trains a model, splits its
  simulations and explains the coverage report that it prints. The start page has an install
  command and a first example, and the quickstart and the README give the CPU installation. (#108)
- The plots of sets show the whole grid and mark empty sets. A second report on an axis takes
  another color by default, and its exact intervals at the same θ are drawn beside the first's.
  The panels of a new corner share the axis of each parameter. (#112)
- The plots of coverage draw the exact 95% intervals: at each θ for `coverage_exact`, in place of
  a band, and on each cell for `coverage`. A map of coverage, also in `plot.pairs`, has a fixed
  scale of colors centered on the nominal level, from 1 − 2α to 1, and rings the θ whose interval
  or band excludes that level on either side. Reports of `power_exact` are points with their
  intervals. (#112)
- Fitted calibrators that were pickled by 0.6.0, and the p-values and confidence sets that
  they returned, no longer load. Fit the calibrator again and compute them again. (#191)
- `fabulous.diagnostics` and `fabulous.examples` are packages. Every public name keeps its
  import path. Example models pickled by an earlier version do not load, nor do calibrators
  fitted with an example's statistic or posterior. (#192)
- P-values and confidence sets evaluate the calibrator once at each grid point, whatever the
  number of observations: `"pvalue"` sets for 1,000 observations on 1,000 points take 0.2 s in
  place of 1.6 s, with less memory. P-values can change in the last digits. (#194)
- `"quantile"` and `"quantile_conformal"` fit their learners to the normal scores of the
  statistics, Φ⁻¹(F̂(t)), and map the cutoffs back. On a statistic whose scale varies by 10⁶
  with θ, the worst coverage of 90% sets from 10,000 pairs rises from 0.28 to 0.87 with
  `"quantile"`. Beside a step in its law, the worst coverage falls from 0.81 to 0.80. Critical
  values change for every learner. An `estimator` of your own now receives normal scores as its
  targets, on which a critical value that is linear in θ is a curve. (#202)
- `LogPosterior`, `PosteriorRatio` and `Calibrator` raise a `CalibrationWarning` for an `sbi`
  posterior built from a likelihood network. Its density leaves out p(x), so its sets cover but
  are longer than they need to be; the message names `fab.adapters.SbiLikelihood`. (#205)
- Error messages for likely mistakes say what to pass. Complex numbers and levels within 1e-12
  of 0 or 1 are refused, and `levels` that are all below 0.5 give a `CalibrationWarning`. (#206)
- A `Grid` of a data frame takes its column names. (#206)
- `coverage` and `power` fit smaller leaves below 112 pairs, so that the estimate depends on θ,
  and return the average below 30. `CoverageReport` and `PowerReport` refuse values that a
  coverage or a volume cannot take. (#207)
- The regressor tutorial learns a variance for the prediction and gives it to
  `Waldo.from_moments`, beside the statistic without one, whose sets miss the lower end of the
  range. The results that a page's code measures are now inserted into its text at every build. The figures that a page's code draws follow the
  site's light or dark theme, and long lines of output wrap. (#216)
- Plots of an unnamed parameter with one column call it θ, as the summaries do, and reports over the
  first of several columns call it θ1 in both. The band of a coverage or power report has a thinner
  edge than its estimate, and the legends of reports have a ground, so that data behind them do not
  read as marks. A report
  of one parameter that was pickled by 0.6.0 shows θ1. (#225)

### Fixed

- Long names of parameters and methods wrap, and new figures leave room for them. (#112)
- The default networks can be fitted inside `torch.no_grad()` and `torch.inference_mode()` and
  under any default device, and their seeded fits no longer depend on the default dtype. (#195)
- NumPy arrays with negative strides, such as `x[::-1]`, can be given to the default networks
  and to functions that return a PyTorch distribution. (#195)
- The networks that a model holds, or that its functions refer to, are evaluated in evaluation
  mode, so a network left in training mode no longer gives sets that undercover. Each module
  has its own mode again afterwards. (#195)
- A parameter outside the declared support of a PyTorch prior or posterior has the statistic
  +∞, where PyTorch raised an error. (#195)
- Seeded fits and posterior draws in several threads equal the same calls in sequence, and
  PyTorch's global random state is left as it was. (#195)
- The membership of a θ for a discrete statistic no longer changes with `batch_size` when the model
  rounds a value differently. Its critical values lie above a value of the statistic by a tolerance
  of at most 2⁻¹⁷ of that value, or of the statistic's typical size if that is larger. (#203)
- Where the statistic is infinite with a probability above α, `"quantile"` and `"pvalue"` sets now
  cover: the critical value is infinite there and the sets contain θ. Sets, p-values and critical
  values agree for infinite statistics. Outside the calibration parameters an infinite statistic
  excludes θ, also where the critical value is infinite, which is new for `"marginal_conformal"` and
  `"partition"`. Fits of `"quantile"` and `"quantile_conformal"` with infinite statistics take about
  twice as long. (#203)
- `inspect.signature` and `help` show the named parameters of each statistic, where they
  showed `(*args, **kwargs)`. (#205)
- Observations of shape (n,) and (n, 1) give the same sets, `0.7 + 0.2` finds a fitted level
  0.9, and the arrays of results and grids stay read-only through `pickle` and
  `copy.deepcopy`. (#206)
- Expected volumes and their bands are never negative, and `hpd_indicators` evaluates the
  posterior in blocks, so its memory no longer grows with the number of pairs times the number
  of grid points. (#207)
- `fit` compares the column names of `nuisance_grid` with those of θ. A grid with the name of any
  column of θ raises unless its names are those of the nuisance columns, in the same order.
  Exchanged columns gave a maximum over wrong values of ν before, without a message.
  `CoverageReport` and `PowerReport` pickled by 0.6.0 can be printed and drawn, and `None` in
  place of a grid or θ raises an error that names the argument. (#223)


## 0.6.0 - 2026-12-08

The first release on PyPI, an alpha: documentation and identity, and the method and API
changes since 0.5.0.

### Added

- A release tag publishes to PyPI once the version installs from TestPyPI, after a
  maintainer approves the `pypi` environment, with the files TestPyPI received (#178).
- `OnOff.critical_value(theta, level, nuisance_grid=...)`: the exact critical value of
  the maximum over a grid of ν, which a calibrator with `nuisance="max"` learns (#79).
- `statistic(name)` on the example models: their statistic as a `fab.Statistic`, with
  `discrete=True` for the models of counts, `Counting` and `OnOff` (#79, DECISIONS #85).
- `Calibrator.critical_values`, `confidence_sets` and `contains` take the calibrator's
  level when it was fitted at exactly one and `level` is not given (#77, DECISIONS #84).
- `Waldo.from_moments(mean)` takes a unit covariance when `cov` is not given, for a point
  predictor without a variance (#89, DECISIONS #83).
- Clearer errors for a model passed where it does not fit: a classifier or ratio
  estimator given to `fab.Calibrator` or `fab.as_posterior` is pointed to `fab.ACORE`
  or `fab.BFF`, a posterior given to `fab.ACORE`, `fab.BFF` or `fab.as_ratio` to
  `fab.LogPosterior` or `fab.Waldo`, an `sbi` trainer to `build_posterior` or `train`,
  an `sbi` density estimator to `build_posterior`, a PyTorch
  distribution over independent coordinates to `torch.distributions.Independent`, and
  `ACORE` or `BFF` without `reference` names its own class (#89).
- `ClassifierRatio.log_ratio` raises before predicting when the classifier was fitted on
  another number of features than θ and the flattened x give (#89).
- `Grid(support=...)`, also on `Grid.regular` and `Grid.sample`: the bounds of each
  parameter's possible values. A set that reaches a bound of the grid that is a bound of
  the support raises no `GridWarning`, nor does a set that covers a grid whose bounds
  are all bounds of the support, so pages and scripts no longer silence the warning for
  sets that reach, say, θ = 0 of a nonnegative θ (#135, DECISIONS #82).
- `fab.expected_coverage` and `fab.ExpectedCoverageReport`: the coverage of any region
  method averaged over held-out pairs at each nominal level, with exact intervals, and
  `fab.plot.expected_coverage`; a how-to guide checks marginal calibration with it and
  with `sbi`'s SBC and TARP, beside local coverage (#157).
- `fab.hpd_indicators` takes several levels and returns one column per level, from one
  evaluation of the posterior on the grid (#157).
- `fab.calibration.backends.NeuralMonotone`: a neural classifier monotone in the cutoff
  by construction, with an exponential moving average of its weights (#148).
- `NeuralQuantile(folds=k)` averages the predictions of k networks, each fitted on all
  but one of k folds of the pairs (#154, DECISIONS #73).
- `method="quantile_conformal"`: `"quantile"` cross-fitted on five folds and shifted by
  the out-of-fold scores (CV+), whose coverage averaged over the proposal is at least
  1 − 2α − √(2/n) in finite samples (#107).
- `fab.plot.pairs(reports)` draws reports over chosen axes as a corner: coverage
  over one parameter on the diagonal and over pairs below it, expected volume above it;
  a how-to guide checks the coverage of three parameters with it (#139).
- `fab.coverage` and `fab.power` take `axes=`, columns of θ to estimate over, averaging
  over the others: coverage and volume of p > 2 parameters in one or two dimensions
  (#137).
- A gallery of three worked examples from physics and astronomy: a signal over a known
  background, a gamma-ray source in on and off regions, and the temperature and size of a
  star from its photometry (#56).
- The site's header shows the mark beside the word mark, and the mark alone on narrow
  screens; the landing page opens with the mark and the tagline; the README opens with
  the mark, the tagline and badges for CI, the docs, test coverage, Python and the
  license (#115).
- `Calibrator.contains(theta, x, level)` decides whether each held-out θᵢ is in the set
  of its xᵢ, with no grid and n evaluations of the statistic: the indicators
  `fab.coverage` takes. It warns when θ shares rows with the calibration set (#77).
- The README's quickstart splits its simulations into calibration and test pairs with
  scikit-learn's `train_test_split`, and checks the sets' coverage on the test pairs
  (#108).
- `fab.calibration.backends.boosting_quantile(level, **options)` and
  `boosting_monotone(dim, **options)`, the default learners of `"quantile"` and
  `"pvalue"`, whose options replace their setting (#92).
- A `"quantile"` calibrator given a level callable warns when a level's learner leaves
  a share of the calibration statistics above its fit far from α, as a learner of the
  mean does at high levels, or fits two levels with values that cannot be a quantile at
  both, as a learner that ignores its level does (#92).
- `Calibrator` accepts a trained posterior, an `sbi` posterior or any object with
  `log_prob(theta, x)`, in place of a statistic, and calibrates its log-posterior
  statistic: `fab.Calibrator(posterior).fit(theta, x)`. A clone shares the posterior
  (#74).
- `fab.plot.style`, the matplotlib settings of fabulous's identity in a light or dark
  theme, and `docs/_scripts/brand.py`, which writes its CSS tokens and marks (#52).
- The documentation site: Sphinx with MyST-NB and numpydoc, in a theme of fabulous's
  own with word mark W3, light and dark, a start page and the API reference, built
  strictly on every pull request and deployed to GitHub Pages from `main` (#68).
- The site's Concepts pages (the Neyman construction, statistics, calibration, local and
  average coverage, nuisances, power and priors) with five figures drawn from the
  package's exact examples at each build, and a Theory page (#54).
- The site's first tutorial, a Gaussian mean, which calibrates a posterior, builds
  confidence sets and diagnoses their coverage against the exact answer (#55).
- A tutorial on a nuisance parameter, the on-off counting experiment, which compares
  the two nuisance strategies and two statistics by their coverage at each background
  (#55).
- A tutorial that turns a scikit-learn regressor into confidence sets, through the Waldo
  statistic of its predictions, on a simulator written in the tutorial (#55).
- A tutorial that diagnoses the credible region of a two-parameter posterior, and a
  region built by hand, with `fab.coverage`, then calibrates the posterior into
  confidence sets and measures their coverage against the exact answer (#55).
- A tutorial that trains an `sbi` neural spline flow on a simulator with a two-mode
  posterior, calibrates it, and counts the coverage of its sets, which can be two
  intervals (#55).
- The site's how-to guides, starting with one that wraps each kind of model (a
  posterior, a posterior that can be sampled, a point predictor, a classifier or ratio
  estimator, and a function) as a statistic and calibrates it (#55).
- A how-to guide on choosing a calibrator, which compares the methods and learners by
  their coverage on a model whose exact coverage is known and on one with a step in its
  law, and uses a learner of one's own (#55).
- A how-to guide on sizing the calibration budget: the budget warning's rule, the local
  error measured against the budget at two levels, and how to spend a small budget (#55).
- A how-to guide on nuisance parameters: laying out the parameters, choosing the
  nuisance grid by where the critical value peaks over ν, checking coverage at fixed ν,
  and the cost of each nuisance (#55).
- A how-to guide on going beyond a grid: testing one value of θ without a grid, zooming
  from a coarse grid to a fine one around the set, and sampling a grid from a prior
  (#55).

### Changed

- The package declares itself alpha, "Development Status :: 3 - Alpha": its API may
  still change in a minor release (DECISIONS #92).
- The docs pages `size-the-budget`, `handle-nuisances`, `credible-region` and
  `go-beyond-a-grid` use the default learner; `size-the-budget`, which takes minutes, is
  stored with its outputs, which a manual workflow refreshes, and a release waits until
  they are current (#175, DECISIONS #90).
- The README and the site's landing page compare fabulous with conformal prediction,
  list the current API, show the quickstart's output, which `tests/test_readme.py`
  checks (DECISIONS #89), and show a credible region beside a confidence set (#56).
- The slow tests run on parallel workers with `pytest-xdist` (`-n auto --dist loadgroup`),
  which joins the `test` group, and CI's slow job stops after an hour (#173).
- `NeuralQuantile`'s minibatch grows with the number of pairs n beyond 2,048, to
  b = ⌈n / 32⌉, so that an epoch takes at most 32 steps, and its learning rate by
  √(b / 64); its `batch_size` defaults to None for this, and 64 gives the former
  network (#163, DECISIONS #79).
- The examples' `confidence_sets` return a `fab.ConfidenceSets`, as
  `Calibrator.confidence_sets` does, in place of a boolean mask, and warn as it does
  when a set touches the grid's boundary (#136, DECISIONS #81).
- `Calibrator(random_state=...)`, an integer seed, a `Generator` or None, seeds `fit`
  and `fit_statistics`, which no longer take `rng`, so that `clone` and scikit-learn's
  model selection carry the seed; `rng=` stays on the calls that draw at inference
  (#73).
- `estimator=` for `"quantile"` and `"quantile_conformal"` takes one unfitted quantile
  regressor, which the calibrator clones for each level, setting its `quantile`, its
  `alpha` beside a quantile loss, or CatBoost's quantile loss; `get_params` and `clone`
  now see into it. `boosting_quantile(**options)` and `catboost_quantile(**options)`
  take no level, and `NeuralQuantile` is passed as an instance (#73).
- A statistic's attributes cannot be rebound or deleted once it is constructed: doing
  so raises `AttributeError`, since calibrators and their clones share it (#73).
- A calibrator with `nuisance_grid` infers `theta_dim` as the columns of θ less the
  grid's dimension, so that `fit` needs it only with `nuisance="average"` (#73).
- `"pvalue"`'s critical values with a `NeuralMonotone` learner evaluate its θ layers
  once instead of at each of the bisection's 60 steps, with the same values:
  377 ms against 31 ms on 1,000 points at three levels (#152, DECISIONS #75).
- `NeuralQuantile` raises `TypeError`, as the package's other size checks do, for a
  size that is not an integer, and now refuses a bool.
- The default learner of `method="pvalue"` is `NeuralMonotone`, in place of the
  boosting classifier `boosting_monotone`, which stays available (#148, DECISIONS #68).
- The default learner of `method="quantile"` and `method="quantile_conformal"` is
  `NeuralQuantile`, in place of the gradient boosting of `boosting_quantile`, which
  stays available (#154, DECISIONS #69).
- `NeuralQuantile` fits an exponential moving average of its weights, decay 0.99 with
  warm-up (`average=0.99`; `average=0` gives the former fit) (#154).
- `NeuralQuantile` shifts its fit, after training, by the q-quantile of its residuals,
  so that a fraction q of the statistics lie at or below it (#154, DECISIONS #74).
- `method="conformal"` is now `method="marginal_conformal"`, which names what it
  guarantees beside `"quantile_conformal"` (#107).
- A new corner of panels, from `fab.plot.sets` for p > 2 and from `fab.plot.pairs`, is
  3 inches per panel, from 2.5, with matplotlib's constrained layout, so that every
  panel's tick labels and the colorbars have room (#139).
- Every public function and method that takes both parameters and observations takes
  the parameters first, as the models' `log_prob(theta, x)` does: `Statistic(fn)` calls
  `fn(theta, x)`, and `Statistic.paired(theta, x)`, `Statistic.grid(grid, x)`,
  `Calibrator.contains(theta, x, level)`, `Calibrator.pvalues(grid, x)`,
  `Calibrator.confidence_sets(grid, x, level)`, `fab.hpd_indicators(posterior, theta,
  x, grid, level)` and the examples' `evaluate(theta, x)` and `confidence_sets(grid, x,
  level)` change their order. A custom statistic written as `fn(x, theta)` must swap
  its arguments (#105).
- A `"quantile"` estimator is fitted to the standardized statistics (t − m)/s, m their
  median and s their interquartile range, and its predictions are mapped back by
  m + s·ĉ (#101). A learner that assumes non-negative or raw-scale targets, or whose
  fit ignores its targets, must be adapted.
- PyTorch ≥ 2.1 is a core dependency, and the `torch` extra is removed: `pip install
  fabulous-sbi` installs it, and the `sbi` extra relies on its floor, since `sbi` alone
  admits older versions (#87, #128). Importing `fabulous` still does not import
  PyTorch.
- `Calibrator.critical_values` evaluates each distinct θ once, so `fab.coverage_exact`,
  which repeats each θ for every replicate, runs about 15 times faster on the on-off
  model, with identical results; the extrapolation warning counts distinct values of θ
  (#79).
- `Calibrator` is a scikit-learn estimator: `get_params`, `set_params` and `clone` work,
  its parameters are checked and `"auto"` resolved at `fit`, the fitted results are
  `statistic_`, `method_`, `levels_` and `n_calibration_` (was `n_calibration`), and an
  unfitted calibrator raises `sklearn.exceptions.NotFittedError` (was `RuntimeError`). A
  clone keeps the same statistic object, and statistics have a readable `repr`.
  `fit_statistics` no longer takes `statistic=`; pass the statistic to `Calibrator` (#70).
- The identity's palette is rose and indigo: Bayes rose, frequentist indigo, an orange
  alert, and a green third color of the cycle in place of the gray, so that a third
  method in `compare` stays apart from the others with each color-vision deficiency (#66).
- The plots draw each role in the identity's color whatever the matplotlib style, in
  the light or dark theme whose background is nearer the one behind the axes: sets,
  p-values and coverage in the frequentist color, the nominal level in the nominal
  color, under-coverage in the alert color, and maps of values and nested sets from a
  tint of the frequentist color to the color itself; regions are outlined in their
  color, one-dimensional nested sets are shaded by level, and one-dimensional coverage
  marks its under-covered estimates in the alert color (#52, #116).
- `compare` gives its methods the identity's frequentist, Bayes and third colors: at
  most three in two dimensions, repeated over the named rows of one dimension
  (#64, #116).

### Removed

- The inherited Sphinx site (`docs/source/`) and the `lf2i` example notebooks
  (`examples/`), which documented the old API (#68).

### Fixed

- `fab.plot.sets` on a two-dimensional grid keys one color per level, each labeled at
  its center, without an undrawn band (#134).

- `"pvalue"` with a discrete statistic reads its learned survival function halfway
  below each value of the statistic, where the step function is flat, rather than at
  its jump, where the learner averaged the two sides into about the mid-p-value. On
  `Counting` at 50,000 pairs its worst coverage deficit at levels 0.68 / 0.90 / 0.95
  falls from 0.148 / 0.096 / 0.066 to 0.078 / 0.045 / 0.042 (#124).
- `"pvalue"` early-stops its boosting classifier on held-out calibration pairs, not
  on held-out rows of the augmented data, whose siblings sharing the pair's statistic
  were in training; the held-out loss then kept falling, and the classifier overfit.
  scikit-learn ≥ 1.7 is now required, for `X_val` (#120).
- `"quantile"` gives the same cutoffs, mapped, for a statistic of any scale or offset:
  it fits its learners to the standardized statistics. Before, the default learner left
  7.7% of the statistics above its level-0.9 cutoff on t · 10⁻⁸, where 10% is expected, and CatBoost and
  `NeuralQuantile` were further off (#101).
- The budget warning of a calibrator fitted without levels says that its level, 0.95,
  is assumed (#92).
- An `estimator` that cannot build a learner is refused at `fit` before the statistic
  runs, naming the argument: for `"pvalue"`, one that scikit-learn cannot clone, such
  as a classifier class; for `"quantile"`, a callable that fails at a level or returns
  an object without `fit` (#92).
- The budget warning also checks a level asked for after fitting, in `critical_values`,
  `confidence_sets` and `PValues.sets`, as the spec says; a calibrator fitted without
  levels was checked only at 0.95 (#95).
- `critical_values` of a `"pvalue"` calibrator whose estimator is not monotone in the
  cutoff raises instead of returning cutoffs that disagree with its sets (#92).
- A PyTorch or `sbi` posterior or ratio model, and `NeuralQuantile.fit`, no longer make
  PyTorch warn that a NumPy array is not writable when given a read-only array (#85).

## 0.5.0 - 2026-12-06

The rebuilt core, with its diagnostics and plots.

### Added

- `pyproject.toml` for the distribution `fabulous-sbi` (Python 3.10 to 3.14), with extras
  `torch`, `sbi` and `catboost`, and the `dev` dependency group (#9).
- `scripts/verify.sh`, the gate: ruff lint and format check, codespell, mypy, fast tests
  (#9).
- Continuous integration: the gate on Linux and macOS with Python 3.10 and 3.14, a job
  without extras, an oldest-dependencies job and slow tests on `main` (#10).
- Golden outputs of the inherited `lf2i` 0.4.2 code in `tests/golden/` (#8).
- The new package's first public names: `Grid` (arbitrary, regular and sampled grids of
  parameter values) and the warning classes `FabulousWarning`, `CalibrationWarning`,
  `GridWarning` and `DataReuseWarning` (#15).
- `fab.examples`: `GaussianMean`, `Heteroscedastic` and `Counting`, models with exact
  critical values, p-values and Neyman sets for testing and tutorials (#16).
- `fab.PosteriorModel` and `fab.RatioModel`, the protocols of trained models;
  `fab.as_posterior` and `fab.as_ratio`; and `fab.adapters` for `sbi` posteriors and ratio
  estimators, PyTorch conditional distributions and scikit-learn classifiers (#17).
- The statistics `fab.Statistic`, `LogPosterior`, `PosteriorRatio`, `Waldo` (from a posterior
  or from given moments), `ACORE` and `BFF`, evaluated on pairs or over a grid in batches,
  with larger values meaning less agreement; `PosteriorRatio` is a difference of log
  densities, finite where the inherited quotient underflowed (#18).
- `fab.Calibrator`, which calibrates a statistic's critical values or p-values as
  functions of θ by quantile regression, an amortized monotone classifier, split
  conformal or partition conformal, with pluggable learners, warnings for small budgets
  and extrapolation, and the projection of cutoffs onto a discrete statistic's values;
  `Statistic(fn, discrete=True)` (#19).
- `fab.calibration.backends`: `catboost_quantile` and `catboost_monotone` (extra
  `catboost`) and `NeuralQuantile` (extra `torch`), calibration learners for
  `Calibrator(estimator=...)`; an unseeded learner is seeded from the calibrator's `rng`
  (#20).
- `benchmarks/calibrators/`, which compares calibration learners by their exact local
  coverage on the examples (#20).
- `Calibrator.confidence_sets` and `Calibrator.pvalues`, which invert the calibrated
  statistic on a `Grid`, at one or several levels from one evaluation; `fab.ConfidenceSets`
  (masks, `volume`, `intervals`, `points`, and `contains`, which decides membership of any θ
  at θ itself) and `fab.PValues`, with `GridWarning`s for truncated or coarse sets (#21).
- `randomize=True` on `Calibrator.pvalues` and `confidence_sets` for `"conformal"` and
  `"partition"`: smoothed conformal p-values, exact where a discrete statistic or ties
  make the default sets conservative (#32).
- Nuisance parameters: `Calibrator(nuisance="max", nuisance_grid=...)`, the supremum
  p-value over a nuisance grid, valid at every (θ, ν), and `nuisance="average"`, valid on
  average over ν; `fit(theta, x, theta_dim=p)` names the parameters of interest; and
  `fab.examples.OnOff`, the on-off counting model with exact laws (#22).
- `nuisance_reference` for `ACORE` and `BFF`, which profile or average the ratio over
  the nuisance parameters (#36).
- A quickstart in the README, run by the tests, and end-to-end coverage tests of the
  pipeline (#23).
- Coverage diagnostics: `fab.coverage`, which estimates C(θ) from held-out sets or any
  method's indicators with a classifier, bootstrap bands and binned Clopper–Pearson
  intervals; `fab.coverage_exact`; `fab.hpd_indicators`; `CoverageReport` and
  `CoverageBins`; and a `DataReuseWarning` when the held-out θ were used to calibrate
  (#43).
- Power diagnostics: `fab.power`, the expected set volume V(θ) from held-out sets or any
  method's volumes, with bootstrap bands; `fab.power_exact`; and `PowerReport` (#43).
- Plots: `fab.plot.sets`, `pvalues`, `coverage`, `power` and `compare` on matplotlib axes,
  and `plot` methods of `ConfidenceSets`, `PValues`, `CoverageReport` and `PowerReport`
  (#44).
- `CITATION.cff`, which credits `lf2i` and the papers of its methods, and a release
  workflow that publishes a tagged version to TestPyPI by trusted publishing after
  approval (#45).

### Changed

- Merged upstream `lf2i` 0.4.2 (#8).
- An interim README that describes the redevelopment (#38).
- `GaussianMean.misspecified_posterior` is twice too narrow by default (`widen=0.5`,
  previously 2.0), so that its credible regions under-cover (#23).
- The sdist holds only the package, its tests and its metadata (#45).

### Removed

- `setup.py`, `setup.cfg`, `environment_dev.yml`, the built HTML under `docs/`, the
  broken inherited tests and the upstream PyPI workflow (#8, #9).
- The inherited `lf2i` package (`src/lf2i/`), its tests, the `legacy` extra and the code
  that recorded the golden outputs; the golden tests now read the recorded outputs alone
  (#23).
