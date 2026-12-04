"""A pilot of 8 base samples, against what SALib measures at larger samples.

The Sobol G function of sobol_g.py, with only the first 8 base samples as the
pilot. The crosses are the widest half-width SALib reports at each larger
sample. Run from the repository root: python examples/small_pilot.py
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from SALib.analyze import sobol
from SALib.test_functions import Sobol_G

import saconfidence as sac

problem = {"num_vars": 8, "names": [f"x{i + 1}" for i in range(8)], "bounds": [[0, 1]] * 8}

Y = Sobol_G.evaluate(sac.sample(problem, 4096, seed=1))
result = sac.estimate(problem, Y[: 8 * 18], seed=1)  # 8 * (2 * 8 + 2) = 144 model runs
print(result)
ax = result.plot()

sizes = 2 ** np.arange(4, 13)
measured = [sobol.analyze(problem, Y[: n * 18], seed=1) for n in sizes]
for a, order in zip(ax, ("ST", "S1", "S2")):
    a.plot(sizes, [np.nanmax(s[order + "_conf"]) for s in measured], "kx", label="Measured")
    a.legend()
plt.savefig("docs/small_pilot.png", dpi=150)
