"""Sobol G function with eight parameters, four of which hardly matter.

Run from the repository root: python examples/sobol_g.py
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from SALib.test_functions import Sobol_G

import saconfidence as sac

problem = {"num_vars": 8, "names": [f"x{i + 1}" for i in range(8)], "bounds": [[0, 1]] * 8}

X = sac.sample(problem, 256, seed=1)  # 256 * (2 * 8 + 2) = 4,608 model runs
result = sac.estimate(problem, Sobol_G.evaluate(X), seed=1)
print(result)
result.plot()
plt.savefig("docs/sobol_g.png", dpi=150)
