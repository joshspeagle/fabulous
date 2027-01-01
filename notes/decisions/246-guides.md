# 246. Guides to power, p-values and warnings

2026-12-31, issue #246. Outcome: **adopted**.

**(a) The guide to power compares paired differences in volume.** Both methods are calibrated on the
same pairs at one level, build sets for the same test pairs, and the difference is taken for each
pair. In the example the noise varies between observations, so pairing divides the standard error by
about three. The guide checks the coverages first and says how much of the difference they explain,
since a method that covers too rarely has smaller sets. It repeats the calibration, because the
standard error from the test pairs leaves out the error of the fitted critical values. In four runs,
a second calibration moved the mean difference by 0.02 to 0.06, against a standard error of 0.015.
Alternatives: an example without varying noise, where pairing changes nothing; two curves of
`fab.power` on one axis, whose bands are those of each method alone.

**(b) The guide says that the coverage check can find a shortfall by chance.** With the page's seed
the p-value of one method is 0.037. Over ten other seeds, one of the 20 p-values was below 0.05, and
the coverage in 20 ranges of θ, from 50,000 pairs, was never below 0.874. The guide judges by the
p-value, which is over all the cells of θ, and calls the lowest estimate alone no evidence. Before
the reader acts on a p-value below 0.05, `coverage_exact` counts the coverage of new observations at
the θ of the shortfall. On the page the lowest estimates, 0.819 and 0.843, become 0.895 and 0.898
with 10,000 observations each. The text holds for a p-value on either side of 0.05. Alternatives:
another seed, which would hide a result that readers will meet; new pairs over the whole range,
which test every θ again but put few observations at the θ that was flagged.

**(c) The guide to p-values gives a limit to what a calibration resolves.** With 20,000 pairs, the
p-value of the default network at an exact value of 0.0001 is too large by a factor of 7 to 39 on
eight seeds. At an exact value of 0.01 the errors go in both directions: the same fits gave 0.003 to
0.014. The guide applies the rule of the budget warning: a learned p-value below the smallest α that
the pairs support is reported as below that α. The counting example, with a learned value near 0.01,
is therefore reported as p < 0.05. Alternative: an example with enough pairs for its p-value,
200,000 for two parameters at α = 0.01, whose fit takes minutes.

**(d) The guide says which θ each p-value is about.** `"marginal_conformal"` averages over all the
calibration θ, so the guide calls its p-values not valid for a test of one θ. On a model whose noise
grows with |θ|, they were at most 0.1 for 26.5% of the observations at θ = 3 and for none at θ = 0.
With `nuisance="max"` the guide expects curves above the band of `fab.plot.pvalues_at`, since the
largest p-value over the nuisance grid is conservative. Randomized p-values have one sentence with a
link, because the page on calibration plots explains them. Alternative: a section with an example,
which would repeat that page.

**(e) The page of warnings is in the reference and quotes each message.** A value that the message
inserts is written as …, so that a reader finds the page by searching for the text. A fast test
takes the messages from the source and compares them with the quotes, class by class. A new, changed
or removed message therefore fails until the page agrees. Alternatives: a page in the how-to guides,
which are read by task and not by lookup; the full text in each docstring of a warning class, where
one class has eleven messages. The search of the source reads one form of the call,
`warnings.warn(message, Category, stacklevel=...)`, and for another form the test fails with a
message that says to write this one. Alternative: reading every form, which needs more code and
serves no call of the package.

**(f) The page says to silence the warning of extrapolation only for impossible θ.** A set can end
before the θ outside the calibration because the extrapolated critical value there is too low. In an
example calibrated on [−2, 2], the 90% set of x = 2 ends at 3.5 and the exact one at 4.9.
Alternative: silencing it when no set comes near those θ, which hides this error.

**(g) The completeness test reads names, and runs nothing.** Each public name and each public method
of a class needs an example in its docstring. Two interfaces that a user's model implements,
`PosteriorModel` and `RatioModel`, have theirs on the class. Each calibration method needs a row on
the calibration page and a fit in the guide to choosing one. Each calibration method and each
statistic must be named by the code of the files that test exact coverage. The last check finds a
new method without a test. It does not judge whether the test is a good one. Alternative: a registry
that each coverage test fills in, which every such test would have to maintain.
