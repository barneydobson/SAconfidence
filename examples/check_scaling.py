"""Does a small pilot predict the interval widths that SALib reports at 4,096 base samples?

For 20 seeds and two test functions, the half-width constant from a pilot is
compared with the one measured at 4,096. Takes about a minute per pilot size.
Run from the repository root: python examples/check_scaling.py [pilot size]
"""

import sys

import numpy as np
import pandas as pd
from SALib.analyze import sobol
from SALib.test_functions import Ishigami, Sobol_G

import saconfidence as sac

PILOT = int(sys.argv[1]) if len(sys.argv) > 1 else 256
LARGE, SEEDS = 4096, 20
CASES = {
    "Ishigami": ({"num_vars": 3, "names": ["x1", "x2", "x3"], "bounds": [[-np.pi, np.pi]] * 3}, Ishigami.evaluate),
    "Sobol G": ({"num_vars": 8, "names": [f"x{i + 1}" for i in range(8)], "bounds": [[0, 1]] * 8}, Sobol_G.evaluate),
}

rows = []
for case, (problem, model) in CASES.items():
    per = 2 * problem["num_vars"] + 2
    for seed in range(SEEDS):
        Y = model(sac.sample(problem, LARGE, seed=seed))
        pilot = sac.estimate(problem, Y[: PILOT * per], seed=seed).by_order()
        s = sobol.analyze(problem, Y, num_resamples=1000, seed=seed + 7)
        measured = {"S1": s["S1_conf"].max(), "ST": s["ST_conf"].max(), "S2": np.nanmax(s["S2_conf"])}
        for order, h in measured.items():
            c = h * LARGE**0.5
            rows.append(
                {
                    "function": case,
                    "order": order,
                    "ratio": pilot.loc[order, "c"] / c,
                    "inside": pilot.loc[order, "c_lo"] <= c <= pilot.loc[order, "c_hi"],
                }
            )
table = pd.DataFrame(rows).groupby(["function", "order"], sort=False)
out = table["ratio"].quantile([0.05, 0.5, 0.95]).unstack().set_axis(["5%", "median", "95%"], axis=1)
out["inside range"] = table["inside"].mean()
print(f"Predicted over measured half-width of the widest interval, pilot of {PILOT} base samples")
print(out.round(2).to_string())
