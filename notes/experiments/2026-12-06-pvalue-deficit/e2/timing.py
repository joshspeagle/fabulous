import sys, time, numpy as np
from common import *
name, n = sys.argv[1], int(sys.argv[2])
for config in sys.argv[3].split(","):
    model, sn, grid, cal, cost = fit_one(name, config, n, 0)
    t0 = time.process_time(); cov = coverage(name, config, model, sn, grid, cal); ce = time.process_time()-t0
    print(name, n, config, f"fit {cost:.1f}s eval {ce:.1f}s n_iter {n_iter(cal)}", "worst", np.round(LEVELS - cov.min(0), 3), flush=True)
