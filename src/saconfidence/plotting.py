"""Plots of a pilot result. As in SALib, each takes an axes and returns it."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cbook import boxplot_stats
from matplotlib.ticker import LogLocator

from .core import ORDER_NAMES


def _axes(ax, target, **labels):
    """Add a line at the target, a grid, and a log y axis with plain numbers."""
    ax.axhline(target, color="k", lw=0.8)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.set(yscale="log", ylabel="Widest interval half-width", **labels)
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter("{x:g}")
    ax.yaxis.set_minor_formatter("")
    return ax


def scaling(result, order="ST", ax=None):
    """Plot the widest interval of an order against base samples.

    The boxes are its half-width inside the pilot: in the blocks the pilot is
    cut into, and in the whole pilot, where the whiskers are the range of
    ``c``. The points are ``c / sqrt(n)`` beyond the pilot, with the same range
    as error bars. The horizontal line is the target.

    Parameters
    ----------
    result : Result
        From :func:`saconfidence.estimate`.
    order : {"ST", "S1", "S2"}
        Total, first or second order.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. The current axes if not given.

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = ax or plt.gca()
    w = result.widest().loc[order]
    t = result.tested[(result.tested["order"] == order) & (result.tested["label"] == w["label"])]
    sizes = sorted(t["size"].unique())
    doublings = np.clip(np.nan_to_num(np.ceil(np.log2(w["n"] / result.n)), nan=1, posinf=12), 1, 12)
    n = result.n * 2.0 ** np.arange(doublings + 1)
    lo, y, hi = (w[c] / np.sqrt(n) for c in ("c_lo", "c", "c_hi"))

    boxes = [boxplot_stats(t.loc[t["size"] == m, "halfwidth"].dropna(), whis=(0, 100))[0] for m in sizes[:-1]]
    half = (hi[0] / y[0]) ** 0.34  # the middle half of a 95% range
    boxes.append({"med": y[0], "q1": y[0] / half, "q3": y[0] * half, "whislo": lo[0], "whishi": hi[0]})
    ax.bxp(boxes, positions=sizes, widths=[0.4 * m for m in sizes], showfliers=False, manage_ticks=False)
    ax.errorbar(n[1:], y[1:], yerr=[(y - lo)[1:], (hi - y)[1:]], marker="o", capsize=3, label="Predicted")
    ax.set_xscale("log", base=2)
    ax.set_xticks(np.concatenate([sizes, n[1:]])[(len(sizes) - 1) % 2 :: 2])  # every other size, with the pilot
    ax.xaxis.set_major_formatter("{x:.0f}")
    return _axes(ax, result.target, xlabel="Base samples", title=ORDER_NAMES[order])


def parameters(result, ax=None, lines=6):
    """Plot the widest interval against model runs, as parameters are left out.

    Parameters
    ----------
    result : Result
        From :func:`saconfidence.estimate`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. The current axes if not given.
    lines : int
        The most numbers of parameters to draw.

    Returns
    -------
    matplotlib.axes.Axes
    """
    ax = ax or plt.gca()
    r = result.runs()
    r = r[r["design"] == r["design"].iloc[-1]]
    r = r.iloc[np.unique(np.linspace(0, len(r) - 1, lines).round().astype(int))]
    per = r["runs"] / r["n_pow2"]
    runs = np.geomspace(result.n * per.max(), 2 * r["runs"].max())
    ax.set_prop_cycle(color=plt.cm.viridis(np.linspace(0, 0.9, len(r))))
    for k, n, p in zip(r["parameters"], r["n"], per):
        ax.plot(runs, result.target * np.sqrt(n * p / runs), label=k)
    ax.legend(title="Parameters kept", loc="upper right", ncols=2)
    ax.set_xscale("log")
    return _axes(ax, result.target, xlabel=f"Model runs, {r['design'].iloc[0]}", title="Fewer parameters")
