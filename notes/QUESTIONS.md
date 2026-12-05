# Open questions for Josh

Each item has the default that work proceeds on until Josh answers. When Josh answers,
the item moves to `DECISIONS.md`.

## Q-11 (2026-12-05): randomized tests for discrete statistics by default?

With a discrete statistic (counts), a non-randomized Neyman set over-covers, and only a
randomized test (accept the boundary atom with a probability chosen to make the size
exactly α; for p-values, P(Λ > t) + U · P(Λ = t)) has exact coverage. Spec §7.2 and S15
offer both and choose the non-randomized, conservative test by default, the convention
of Clopper–Pearson and Feldman–Cousins, because a randomized set depends on a draw that
is not part of the data and two analyses of the same data can then disagree.

**Default until answered:** non-randomized by default, `randomize=True` available.
