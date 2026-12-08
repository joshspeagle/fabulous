# Announcement of 0.6.0 (draft for Josh)

The text below is for Josh to post when 0.6.0 is on PyPI. Its figures are the README
quickstart's printed output; edit freely.

---

**fabulous 0.6.0 (alpha) is on PyPI.** It turns a simulation-based inference model, such
as a neural posterior, a likelihood-ratio classifier or a point predictor, into
confidence sets that cover the true parameters at the nominal level at every value of
the parameters, not only on average over a prior. It is a redevelopment of `lf2i`, written in Ann B. Lee's group at Carnegie Mellon, and
of its LF2I framework.

The construction is Neyman inversion: fabulous calibrates a test statistic's critical
values as a function of θ on simulated pairs, and keeps every θ that the calibrated test
does not reject. Conformal prediction calibrates one cutoff for all the data, so it
covers on average; fabulous calibrates the cutoff at each θ. The package also diagnoses
the local coverage of any method that produces regions, credible regions included, so
you can see where a posterior's 90% regions cover less than 90%.

In the README's quickstart, a calibrated Gaussian-mean posterior gives 90% sets whose
estimated local coverage averages 0.909 over 1,000 held-out θ; at no θ does the
estimate's upper band fall below 0.9.

```bash
pip install fabulous-sbi            # add [sbi] for the sbi adapters
```

- Documentation, with tutorials and a gallery: https://joshspeagle.com/fabulous/
- Code: https://github.com/joshspeagle/fabulous

This is an alpha: the API may still change in a minor release. Issues and comments are
welcome.
