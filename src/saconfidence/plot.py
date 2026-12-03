"""One figure for a :class:`saconfidence.Result`.

Blue is what the pilot measured, darker for larger blocks. Orange is what the
scaling predicts beyond the pilot.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .core import FIRST_TOTAL, ORDER_NAMES, SECOND

INK, INK2, GRID, AXIS, SURFACE = "#0b0b0b", "#52514a", "#e1e0d9", "#c3c2b7", "#ffffff"
BLUES = LinearSegmentedColormap.from_list("tested", ["#cfe1f8", "#86b6ef", "#2a78d6", "#0d366b"])
ORANGES = LinearSegmentedColormap.from_list("predicted", ["#8a3413", "#eb6834", "#f6b999"])
PRED = "#eb6834"
RC = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "axes.labelsize": 10,
    "axes.labelcolor": INK2,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "legend.fontsize": 9,
}


def _ramp(cmap, k):
    return [to_hex(cmap(x)) for x in (np.linspace(0, 1, k) if k > 1 else [0.66])]


def _log2_axis(ax, lo, hi):
    """Base-two log x axis with at most seven plain-number ticks."""
    a, b = int(np.floor(np.log2(lo))), int(np.ceil(np.log2(hi)))
    step = max(1, int(np.ceil((b - a) / 6)))
    ticks = [2.0**k for k in range(a, b + 1, step)]
    ax.set_xscale("log", base=2)
    ax.set_xlim(lo, hi)
    ax.set_xticks([t for t in ticks if lo <= t <= hi])
    ax.set_xticklabels([f"{int(t):,}" for t in ticks if lo <= t <= hi])
    ax.minorticks_off()


def _scaling(ax, res, order, target, shades):
    """Half-widths of the widest interval in each block, and the scaling beyond the pilot."""
    e, n = res.exponent, res.n
    idx = res.indices[res.indices["order"] == order]
    o = res.by_order(target).loc[order]
    w = idx.loc[idx["c"].idxmax()]
    t = res.tested[(res.tested["order"] == order) & (res.tested["p1"] == w["p1"]) & (res.tested["p2"] == w["p2"])]
    sizes = sorted(res.sizes)
    seen = [target]
    for m, col in zip(sizes, shades):
        h = t.loc[t["size"] == m, "halfwidth"]
        h = h[np.isfinite(h) & (h > 0)]
        seen += list(h)
        if len(h) > 1:
            ax.boxplot(
                h,
                positions=[m],
                widths=0.42 * m,
                whis=(0, 100),
                patch_artist=True,
                manage_ticks=False,
                boxprops={"facecolor": col, "edgecolor": INK2, "linewidth": 0.8},
                medianprops={"color": INK, "linewidth": 1.4},
                whiskerprops={"color": INK2, "linewidth": 0.8},
                capprops={"color": INK2, "linewidth": 0.8},
                zorder=3,
            )
        elif len(h):
            ax.plot(m, h.iloc[0], "s", ms=8, color=col, mec=INK2, mew=0.8, zorder=3)
    hi = min(max(4 * n, 1.8 * o["n_hi"] if np.isfinite(o["n_hi"]) else 0), n * 2.0**14)
    lo = sizes[0] / 1.7
    x = np.array([sizes[0], hi])
    ax.plot(x, np.median(idx["c"]) * x**-e, color=INK2, lw=1, ls=(0, (4, 2)), zorder=2)
    ax.plot(x, o["c"] * x**-e, color=PRED, lw=1.6, zorder=2)
    future = n * 2.0 ** np.arange(1, 15)
    future = future[future <= hi / 1.15]
    future = future[:: max(1, int(np.ceil(len(future) / 6)))]
    y = o["c"] * future**-e
    ax.errorbar(
        future,
        y,
        yerr=[y - o["c_lo"] * future**-e, o["c_hi"] * future**-e - y],
        fmt="o",
        ms=5,
        color=PRED,
        mec=SURFACE,
        mew=1,
        ecolor=PRED,
        elinewidth=1.4,
        capsize=3,
        zorder=4,
    )
    ax.axhline(target, color=INK2, lw=0.9, zorder=1)
    if np.isfinite(o["n"]) and lo < o["n"] < hi:
        ax.errorbar(
            o["n"],
            target,
            xerr=[[o["n"] - o["n_lo"]], [o["n_hi"] - o["n"]]],
            fmt="D",
            ms=6.5,
            color=INK,
            mec=SURFACE,
            mew=1,
            ecolor=INK,
            elinewidth=1.4,
            capsize=3,
            zorder=5,
        )
    _log2_axis(ax, lo, hi)
    ax.set_yscale("log")
    bottom = min(min(seen), o["c_lo"] * hi**-e) / 1.6
    top = max(max(seen), o["c"] * sizes[0] ** -e) * 2.4
    ax.set_ylim(bottom, top)
    ticks = [v for v in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5) if bottom <= v <= top]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{v:g}" for v in ticks])
    ax.minorticks_off()
    title = f"{ORDER_NAMES[order]}: widest is {o['worst']}"
    ax.set_title(title if len(title) <= 42 else f"{ORDER_NAMES[order]}: widest is\n{o['worst']}")
    ax.set_xlabel("Base samples n")
    need = "not reachable" if not np.isfinite(o["n"]) else f"{int(np.ceil(o['n'])):,}"
    span = "" if not np.isfinite(o["n_hi"]) else f" ({int(np.ceil(o['n_lo'])):,} to {int(np.ceil(o['n_hi'])):,})"
    ax.text(
        0.98,
        0.97,
        f"±{target:g} needs n = {need}{span}\nfitted slope {-o['exponent_fit']:.2f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color=INK,
    )


def _indices(ax, res, target, top, shades, n_use):
    """The largest indices of each order with their intervals, measured and expected."""
    need = res.needs(target)
    rows = [need[need["order"] == o].assign(a=lambda d: d["value"].abs()).nlargest(top, "a") for o in ORDER_NAMES]
    rows = [r for r in rows if len(r)]
    sizes = sorted(res.sizes)
    step = 0.72 / (len(sizes) + 1)
    y, labels, ys = 0.0, [], []
    for group in rows:
        for _, r in group.iterrows():
            t = res.tested[
                (res.tested["order"] == r["order"])
                & (res.tested["p1"] == r["p1"])
                & (res.tested["p2"] == r["p2"])
                & (res.tested["block"] == 0)
            ].set_index("size")
            for k, (m, col) in enumerate(zip(sizes, shades)):
                yy = y + 0.36 - step * (k + 0.5)
                v, h = t.loc[m, "value"], t.loc[m, "halfwidth"]
                ax.hlines(yy, v - h, v + h, color=col, lw=2.4, zorder=3, capstyle="round")
                ax.plot(v, yy, "o", ms=4.2, color=col, mec=SURFACE, mew=0.8, zorder=4)
            yy = y + 0.36 - step * (len(sizes) + 0.5)
            h = r["c"] * n_use**-res.exponent
            ax.hlines(yy, r["value"] - h, r["value"] + h, color=PRED, lw=2.4, zorder=3, capstyle="round")
            labels.append(f"{r['order']}  {r['label']}")
            ys.append(y)
            y -= 1
        y -= 0.45
    ax.axvline(0, color=INK2, lw=0.9, zorder=2)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(min(ys) - 0.7, 0.7)
    ax.set_xlabel("Index and its interval")
    ax.set_title("Largest indices")
    handles = [Patch(color=c) for c in shades] + [Patch(color=PRED)]
    ax.legend(
        handles,
        [f"n = {m:,}" for m in sizes] + [f"expected at {n_use:,}"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        columnspacing=1.2,
        handlelength=1.2,
    )


def _curves(ax, res, target, design):
    """Widest half-width against model runs, for fewer and fewer parameters."""
    fp = res.fewer_parameters(target)
    fp = fp[fp["design"] == design].reset_index(drop=True)
    pick = sorted(set(np.linspace(0, len(fp) - 1, min(len(fp), 6)).round().astype(int)))
    cols = _ramp(ORANGES, len(pick))
    need = fp["n"] * fp["runs_per_base_sample"]
    need = need[np.isfinite(need)]
    centre = need.median() if len(need) else res.n * fp["runs_per_base_sample"].max()
    lo, hi = min(centre, need.min() if len(need) else centre) / 6, max(centre, need.max() if len(need) else centre) * 6
    x = np.array([lo, hi])
    for i, col in zip(pick, cols):
        r = fp.loc[i]
        ax.plot(x, r["c"] * (x / r["runs_per_base_sample"]) ** -res.exponent, color=col, lw=1.8, zorder=3)
        if np.isfinite(r["n"]):
            ax.plot(r["n"] * r["runs_per_base_sample"], target, "o", ms=5.5, color=col, mec=SURFACE, mew=1, zorder=4)
    ax.axhline(target, color=INK2, lw=0.9, zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    xt = [m * 10.0**k for k in range(0, 12) for m in (1, 2, 5) if lo <= m * 10.0**k <= hi]
    ax.set_xticks(xt[:: max(1, int(np.ceil(len(xt) / 5)))])
    ax.xaxis.set_major_formatter(lambda v, _: f"{int(v):,}")
    bottom, top = ax.get_ylim()
    ticks = [v for v in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5) if bottom <= v <= top]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Model runs")
    ax.set_title("Widest interval, by number of parameters")
    labels = [f"{k} parameter" + ("s" if k > 1 else "") for k in fp.loc[pick, "parameters"]]
    ax.legend([Line2D([], [], color=c, lw=1.8) for c in cols], labels, loc="lower left", handlelength=1.6)


def _runs(ax, res, target):
    """Model runs needed against the number of parameters kept."""
    fp = res.fewer_parameters(target)
    counts = sorted(fp["parameters"].unique(), reverse=True)
    pos = {k: i for i, k in enumerate(counts)}
    for design, filled in ((SECOND, True), (FIRST_TOTAL, False)):
        d = fp[fp["design"] == design]
        d = d[np.isfinite(d["n"])]
        if d.empty:
            continue
        x = d["parameters"].map(pos)
        y = d["n"] * d["runs_per_base_sample"]
        ax.plot(x, y, color=PRED, lw=1.4, ls="-" if filled else (0, (4, 2)), zorder=2)
        ax.errorbar(
            x,
            y,
            yerr=[y - d["runs_lo"], d["runs_hi"] - y],
            fmt="o",
            ms=5.5,
            color=PRED,
            mfc=PRED if filled else SURFACE,
            mec=PRED,
            mew=1.4,
            ecolor=PRED,
            elinewidth=1.3,
            capsize=3,
            zorder=3,
            label=design.capitalize(),
        )
    first = fp.drop_duplicates("parameters").set_index("parameters")
    ax.set_xticks(range(len(counts)))
    dropped = ["all" if not first.loc[k, "dropped"] else f"− {first.loc[k, 'dropped']}" for k in counts]
    label = "Parameters kept, and the one dropped at each step"
    if sum(len(d) for d in dropped) <= 40:
        ax.set_xticklabels([f"{k}\n{d}" for k, d in zip(counts, dropped)])
    elif len(counts) <= 10:
        ax.set_xticklabels(
            [f"{k}: {d}" for k, d in zip(counts, dropped)], rotation=35, ha="right", rotation_mode="anchor"
        )
    else:
        # Too many names to print: fewer_parameters() lists the order they are dropped in.
        ax.set_xticklabels([str(k) if i % 2 == 0 else "" for i, k in enumerate(counts)])
        label = "Parameters kept, least influential dropped first"
    ax.set_xlim(-0.5, len(counts) - 0.5)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(lambda v, _: f"{int(v):,}")
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(label)
    ax.set_title("Model runs needed")
    ax.legend(loc="upper right")


def plot(result, target: float | None = None, top: int = 3, path: str | None = None):
    """Draw the pilot's intervals, their scaling and the effect of fewer parameters.

    Top row, one panel per order: box plots of the half-width of the widest
    interval, measured in every block of each size, its ``c / sqrt(n)`` line
    with a range at larger sample sizes, and the sample size at which it meets
    the target. Bottom row: the largest indices with their
    measured and expected intervals, the widest half-width against model runs
    for fewer and fewer parameters, and the model runs each case needs.

    Args:
        result: A :class:`saconfidence.Result`.
        target: Half-width to aim for. Defaults to the result's own.
        top: How many indices of each order to show in the bottom-left panel.
        path: If given, the figure is saved there.
    """
    target = result.target if target is None else target
    orders = [o for o in ORDER_NAMES if o in set(result.indices["order"])]
    shades = _ramp(BLUES, len(result.sizes))
    runs = result.runs(target).iloc[-1]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.8), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.12, h_pad=0.14, hspace=0.06)
        for ax, order in zip(axes[0], orders):
            _scaling(ax, result, order, target, shades)
        for ax in axes[0][len(orders) :]:
            ax.axis("off")
        axes[0][0].set_ylabel(f"{result.conf_level:.0%} interval half-width")
        _indices(axes[1][0], result, target, top, shades, int(runs["n_pow2"]))
        _curves(axes[1][1], result, target, runs["design"])
        axes[1][1].set_ylabel(f"{result.conf_level:.0%} interval half-width")
        _runs(axes[1][2], result, target)
        handles = [
            Patch(facecolor=shades[len(shades) // 2], edgecolor=INK2, linewidth=0.8),
            Line2D([], [], color=PRED, lw=1.6, marker="o", ms=5, mec=SURFACE),
            Line2D([], [], color=INK, lw=1.4, marker="D", ms=6, mec=SURFACE),
            Line2D([], [], color=INK2, lw=1, ls=(0, (4, 2))),
            Line2D([], [], color=INK2, lw=0.9),
        ]
        labels = [
            "Widest interval measured in the pilot, over its blocks (darker for larger blocks)",
            "Its scaling beyond the pilot, with range",
            "Sample size that meets the target, with range",
            "Scaling of the median interval",
            f"Target ±{target:g}",
        ]
        per = int(runs["runs_per_base_sample"])
        headline = (
            f"Pilot of {result.n:,} base samples ({result.n * per:,} runs, {len(result.names)} parameters). "
            f"Intervals of ±{target:g} need n = {int(runs['n_pow2']):,}, which is {int(runs['runs']):,} runs "
            + ("with second order." if runs["design"] == SECOND else "for first and total order.")
        )
        legend = fig.legend(
            handles,
            labels,
            loc="outside upper left",
            ncol=3,
            columnspacing=1.6,
            title=headline,
            title_fontsize=12,
            alignment="left",
        )
        legend.get_title().set_position((0, 6))
        if path:
            fig.savefig(path, dpi=160)
    return fig
