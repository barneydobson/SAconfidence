"""Plots of a pilot result. As in SALib, each takes an axes and returns it."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator

from .core import ORDER_NAMES


def _axes(ax, target, **labels):
    """A line at the target, and a log y axis with plain numbers."""
    ax.axhline(target, color="k", lw=0.8)
    ax.set(yscale="log", ylabel="Widest interval half-width", **labels)
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter("{x:g}")
    ax.yaxis.set_minor_formatter("")
    return ax


def scaling(result, order="ST", ax=None):
    """The widest interval of an order against base samples.

    The boxes are its half-width in the blocks the pilot is cut into. The
    points are the whole pilot and ``c / n**exponent`` beyond it, with the
    range of ``c`` as error bars. The horizontal line is the target.
    """
    ax = ax or plt.gca()
    w = result.indices[result.indices["order"] == order].nlargest(1, "c").iloc[0]
    t = result.tested
    t = t[(t["order"] == order) & (t["p1"] == w["p1"]) & (t["p2"] == w["p2"])]
    blocks = result.sizes[:0:-1]
    ax.boxplot(
        [t.loc[t["size"] == m, "halfwidth"].dropna() for m in blocks],
        positions=blocks,
        widths=[0.4 * m for m in blocks],
        whis=(0, 100),
        manage_ticks=False,
    )
    e = result.exponent
    doublings = np.ceil(np.log2((w["c"] / result.target) ** (1 / e) / result.n))
    n = result.n * 2.0 ** np.arange(np.clip(np.nan_to_num(doublings, nan=1, posinf=12), 1, 12) + 1)
    lo, y, hi = (w[c] / n**e for c in ("c_lo", "c", "c_hi"))
    ax.errorbar(n, y, yerr=[y - lo, hi - y], marker="o", capsize=3)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter("{x:.0f}")
    return _axes(ax, result.target, xlabel="Base samples", title=ORDER_NAMES[order])


def parameters(result, ax=None, lines=6):
    """The widest interval against model runs, as parameters are left out.

    Parameters are dropped as in :meth:`Result.fewer_parameters`. At most
    ``lines`` numbers of parameters are drawn.
    """
    ax = ax or plt.gca()
    fp = result.fewer_parameters()
    fp = fp[fp["design"] == fp["design"].iloc[-1]]
    fp = fp.iloc[np.unique(np.linspace(0, len(fp) - 1, lines).round().astype(int))]
    runs = np.geomspace(result.n * fp["runs_per_base_sample"].max(), 2 * fp["runs"].max())
    ax.set_prop_cycle(color=plt.cm.viridis(np.linspace(0, 0.9, len(fp))))
    for _, r in fp.iterrows():
        ax.plot(runs, r["c"] * (r["runs_per_base_sample"] / runs) ** result.exponent, label=r["parameters"])
    ax.legend(title="Parameters kept", loc="upper right", ncols=2)
    ax.set_xscale("log")
    return _axes(ax, result.target, xlabel=f"Model runs, {fp['design'].iloc[0]}", title="Fewer parameters")
