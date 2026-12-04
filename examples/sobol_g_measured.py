"""The pilot of sobol_g.py, against what SALib measures at larger samples.

The crosses are the widest half-width SALib reports as the sample grows from
the 16 base samples of the pilot to 4,096.
Run from the repository root: python examples/sobol_g_measured.py
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from SALib.analyze import sobol
from SALib.test_functions import Sobol_G

import saconfidence as sac
from saconfidence.plotting import scaling

problem = {"num_vars": 8, "names": [f"x{i + 1}" for i in range(8)], "bounds": [[0, 1]] * 8}

Y = Sobol_G.evaluate(sac.sample(problem, 4096, seed=1))
result = sac.estimate(problem, Y[: 16 * 18], seed=1)  # the pilot: the first 16 base samples

sizes = 2 ** np.arange(5, 13)
measured = [sobol.analyze(problem, Y[: n * 18], seed=1) for n in sizes]
_, ax = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
for a, order in zip(ax, ("ST", "S1", "S2")):
    scaling(result, order, a)
    a.plot(sizes, [np.nanmax(s[order + "_conf"]) for s in measured], "kx", label="Measured, widest")
    a.legend(loc="upper right")
plt.savefig("docs/sobol_g_measured.png", dpi=150)
