"""Check: the quadrature coverage equals the exact critical-value coverage for a monotone learner."""
import numpy as np
from common import *
for name in ["gaussian", "heteroscedastic"]:
    model, sn, grid, cal, cost = fit_one(name, "pv_default", 10000, 0)
    law = model.law(grid, statistic=sn)
    a = law_coverage(law, cal.critical_values(grid, LEVELS))
    b = quad(cal, grid, law.ppf(U), 1 - LEVELS)
    print(name, "max |quad - exact| =", np.abs(a - b).max(), "worst exact", LEVELS - a.min(0), "worst quad", LEVELS - b.min(0))
