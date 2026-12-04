"""What a half-width is, and how it shrinks as the sample grows.

One Sobol index of the Ishigami function with its 95% confidence interval, at
four sample sizes. Run from the repository root: python examples/half_width.py
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from SALib.analyze import sobol
from SALib.test_functions import Ishigami

import saconfidence as sac

problem = {"num_vars": 3, "names": ["x1", "x2", "x3"], "bounds": [[-np.pi, np.pi]] * 3}
Y = Ishigami.evaluate(sac.sample(problem, 4096, seed=1))

sizes = [64, 256, 1024, 4096]
results = [sobol.analyze(problem, Y[: n * 8], num_resamples=1000, seed=1) for n in sizes]
value = np.array([s["ST"][0] for s in results])
half = np.array([s["ST_conf"][0] for s in results])

fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
ax.axhline(0.558, color="k", lw=0.8, ls="--", label="True value")
ax.errorbar(sizes, value, yerr=half, fmt="o", capsize=4, label="Estimate and 95% confidence interval")
ax.annotate("", (80, value[0]), (80, value[0] + half[0]), arrowprops={"arrowstyle": "<->"})
ax.text(88, value[0] + half[0] / 2, f"half-width\n{half[0]:.2f}", va="center")
for n, v, h in zip(sizes[1:], value[1:], half[1:]):
    ax.text(n * 1.12, v + h / 2, f"{h:.2f}", va="center")
ax.set_xscale("log", base=2)
ax.set_xticks(sizes, [f"{n:,}" for n in sizes])
ax.set(xlabel="Base samples", ylabel="Total-order index of x1", xlim=(45, 7000))
ax.grid(True)
ax.set_axisbelow(True)
ax.legend(loc="lower right")
fig.savefig("docs/half_width.png", dpi=150)
print(dict(zip(sizes, zip(value.round(2), half.round(2)))))
