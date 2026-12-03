"""Sobol G function with eight parameters, four of which hardly matter.

Run from the repository root: python examples/sobol_g.py
"""

from math import ceil

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from SALib.test_functions import Sobol_G

import saconfidence as sac

problem = {"num_vars": 8, "names": [f"x{i + 1}" for i in range(8)], "bounds": [[0, 1]] * 8}

# A pilot of 256 base samples: 256 * (2 * 8 + 2) = 4,608 model runs.
result = sac.run(problem, Sobol_G.evaluate, n=256, seed=1)
print(result.summary())
result.plot()
plt.savefig("docs/sobol_g.png", dpi=150)

# Test the projection for six parameters with a new pilot, the last two held at 0.5.
columns = ["worst", "n", "n_lo", "n_hi"]
whole = lambda v: f"{ceil(v):,}"  # noqa: E731
keep = problem["names"][:6]
print("\nProjected from the pilot of eight parameters, base samples needed:")
print(result.by_order(keep=keep)[columns].to_string(float_format=whole))
fewer, model = sac.fix(problem, Sobol_G.evaluate, {"x7": 0.5, "x8": 0.5})
print("\nNew pilot of six parameters:")
print(sac.run(fewer, model, n=256, seed=1).by_order()[columns].to_string(float_format=whole))
