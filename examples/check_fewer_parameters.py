"""Does the fewer-parameters projection match a run with those parameters held fixed?

A pilot of the Sobol G function with eight parameters is projected to six, four,
three and two parameters. Each projection is compared with the half-width
measured at 4,096 base samples with the other parameters fixed at 0.5.
Run from the repository root: python examples/check_fewer_parameters.py
"""

import numpy as np
import pandas as pd
from SALib.analyze import sobol
from SALib.test_functions import Sobol_G

import saconfidence as sac

PILOT, LARGE, SEEDS = 256, 4096, 20
problem = {"num_vars": 8, "names": [f"x{i + 1}" for i in range(8)], "bounds": [[0, 1]] * 8}

rows = []
for kept in (6, 4, 3, 2):
    keep = problem["names"][:kept]
    small, model = sac.fix(problem, Sobol_G.evaluate, {name: 0.5 for name in problem["names"][kept:]})
    for seed in range(SEEDS):
        projected = sac.run(problem, Sobol_G.evaluate, n=PILOT, seed=seed).by_order(keep=keep)
        Y = model(sac.sample(small, LARGE, seed=seed + 100))
        s = sobol.analyze(small, Y, num_resamples=500, seed=seed)
        measured = {"S1": s["S1_conf"].max(), "ST": s["ST_conf"].max(), "S2": np.nanmax(s["S2_conf"])}
        for order, h in measured.items():
            c = h * LARGE**0.5
            rows.append(
                {
                    "kept": kept,
                    "order": order,
                    "ratio": projected.loc[order, "c"] / c,
                    "inside": projected.loc[order, "c_lo"] <= c <= projected.loc[order, "c_hi"],
                }
            )
table = pd.DataFrame(rows).groupby(["kept", "order"], sort=False)
out = table["ratio"].quantile([0.05, 0.5, 0.95]).unstack().set_axis(["5%", "median", "95%"], axis=1)
out["inside range"] = table["inside"].mean()
print("Projected over measured half-width of the widest interval")
print(out.round(2).to_string())
