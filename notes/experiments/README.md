# Experiments

Each directory holds one experiment: its scripts, their records and a README that
states its question, setup, results and the commit it ran at. The scripts run against
the package as it was at that commit. Scripts from before #105 call the public API in
its earlier order, with observations before parameters, as in `statistic.grid(x, grid)`
and `model.evaluate(x, theta)`; at a later commit they need their arguments swapped.
