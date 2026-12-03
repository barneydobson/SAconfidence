"""Estimate, from a small pilot sample, how many model runs Sobol indices need.

The half-width of a bootstrap confidence interval on a Sobol index falls as
``1 / sqrt(n)`` with the number of base samples ``n``. So the half-widths
measured on a small pilot give the constant ``c`` in ``half-width = c / sqrt(n)``,
and the ``n`` at which every interval is as narrow as a target follows from it.

The pilot is an ordinary SALib Sobol (Saltelli) sample. It is analysed whole
and in disjoint blocks of half, a quarter and an eighth of its size. The whole
pilot gives ``c``. The blocks test the scaling and give the uncertainty of ``c``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, log2

import numpy as np
import pandas as pd
from SALib.analyze import sobol as _analyze
from SALib.sample import sobol as _sample
from scipy import stats

ORDER_NAMES = {"S1": "First order", "ST": "Total order", "S2": "Second order"}
FIRST_TOTAL, SECOND = "first and total order", "with second order"


def _names(problem: dict) -> list[str]:
    """Parameter names, or group names if the problem defines groups."""
    groups = problem.get("groups")
    return list(dict.fromkeys(groups)) if groups else list(problem["names"])


def _pow2(n: float) -> int:
    """Smallest power of two that is at least n."""
    return 1 if not np.isfinite(n) or n <= 1 else 2 ** ceil(log2(n))


def sample(problem: dict, n: int = 256, calc_second_order: bool = True, seed: int = 0) -> np.ndarray:
    """Pilot sample: SALib's scrambled Sobol sample of ``n`` base samples.

    Run the model on the rows in the order given. ``n`` should be a power of two.
    """
    return _sample.sample(problem, n, calc_second_order=calc_second_order, scramble=True, seed=seed)


def _analyse(problem, names, y, second, conf_level, num_resamples, seed):
    """One SALib analysis as rows of (order, p1, p2, value, half-width)."""
    with np.errstate(all="ignore"):
        s = _analyze.analyze(
            problem, y, calc_second_order=second, num_resamples=num_resamples, conf_level=conf_level, seed=seed
        )
    rows = [(o, nm, "", s[o][i], s[o + "_conf"][i]) for o in ("S1", "ST") for i, nm in enumerate(names)]
    if second:
        d = len(names)
        rows += [
            ("S2", names[i], names[j], s["S2"][i, j], s["S2_conf"][i, j]) for i in range(d) for j in range(i + 1, d)
        ]
    return rows


def estimate(
    problem: dict,
    Y,
    target: float = 0.05,
    calc_second_order: bool = True,
    conf_level: float = 0.95,
    num_resamples: int = 200,
    levels: int = 4,
    min_block: int = 32,
    exponent: float = 0.5,
    seed: int = 0,
) -> Result:
    """Estimate the sample size that Sobol indices need, from pilot model output.

    Args:
        problem: A SALib problem dictionary.
        Y: Model output for a SALib Sobol sample of the problem, in sample order.
        target: The half-width the confidence intervals should reach. Every index
            larger than this is then distinguishable from zero.
        calc_second_order: Whether the sample was made with second-order terms.
        conf_level: Confidence level of the intervals.
        num_resamples: Bootstrap resamples in each SALib analysis.
        levels: How many block sizes to test: the pilot, half of it, a quarter, ...
        min_block: Smallest block, in base samples, that is analysed.
        exponent: Assumed scaling, half-width = c / n**exponent.
        seed: Seed for the bootstrap.
    """
    Y = np.asarray(Y, dtype=float).ravel()
    names = _names(problem)
    d = len(names)
    per = 2 * d + 2 if calc_second_order else d + 2
    if Y.size == 0 or Y.size % per:
        raise ValueError(f"Y has {Y.size} values, which is not a multiple of {per} runs per base sample.")
    if not np.isfinite(Y).all():
        raise ValueError("Y has non-finite values. Replace or rerun the failed model runs first.")
    n = Y.size // per
    sizes = [n // 2**k for k in range(levels) if n // 2**k >= min_block]
    if len(sizes) < 2:
        raise ValueError(f"The pilot has {n} base samples. It needs at least {2 * min_block} to test the scaling.")

    records = []
    for k, m in enumerate(sizes):
        for j in range(n // m):
            y = Y[j * m * per : (j + 1) * m * per]
            for o, p1, p2, v, h in _analyse(
                problem, names, y, calc_second_order, conf_level, num_resamples, seed + 1000 * k + j
            ):
                records.append((o, p1, p2, m, j, v, h))
    tested = pd.DataFrame(records, columns=["order", "p1", "p2", "size", "block", "value", "halfwidth"])

    z = stats.norm.ppf(0.5 + conf_level / 2)
    rows = []
    for (o, p1, p2), g in tested.groupby(["order", "p1", "p2"], sort=False):
        full = g[g["size"] == n].iloc[0]
        h = g["halfwidth"].where(g["halfwidth"] > 0)
        g = g.assign(logh=np.log(h), u=np.log(h) + exponent * np.log(g["size"]))
        c = full["halfwidth"] * n**exponent
        # Spread of log c between blocks, scaled to the size of the whole pilot.
        by = g[g["size"] < n].groupby("size")["u"].agg(["var", "count"]).dropna()
        dof = int((by["count"] - 1).sum())
        var = ((by["count"] - 1) * by["var"] * by.index / n).sum() / dof if dof > 0 else np.nan
        spread = np.exp(stats.t.ppf(0.5 + conf_level / 2, dof) * np.sqrt(var + 0.5 / num_resamples)) if dof else np.nan
        means = g.groupby("size")["logh"].mean().dropna()
        fit = -np.polyfit(np.log(means.index), means.to_numpy(), 1)[0] if len(means) >= 3 else np.nan
        small = g[g["size"] == sizes[-1]]
        ratio = z * small["value"].std() / small["halfwidth"].mean() if len(small) >= 4 else np.nan
        rows.append(
            {
                "order": o,
                "p1": p1,
                "p2": p2,
                "label": f"{p1} × {p2}" if p2 else p1,
                "value": full["value"],
                "halfwidth": full["halfwidth"],
                "c": c,
                "c_lo": c / spread,
                "c_hi": c * spread,
                "exponent_fit": fit,
                "block_ratio": ratio,
            }
        )
    return Result(
        problem=problem,
        names=names,
        n=n,
        calc_second_order=calc_second_order,
        target=target,
        conf_level=conf_level,
        exponent=exponent,
        sizes=sizes,
        tested=tested,
        indices=pd.DataFrame(rows),
    )


def run(problem: dict, model, n: int = 256, calc_second_order: bool = True, seed: int = 0, **kwargs) -> Result:
    """Sample a pilot, run ``model`` on it and estimate the sample size needed.

    ``model`` takes the sample as an array with one row per run and returns one
    output per row. Other arguments go to :func:`estimate`.
    """
    X = sample(problem, n, calc_second_order, seed)
    return estimate(problem, model(X), calc_second_order=calc_second_order, seed=seed, **kwargs)


def fix(problem: dict, model, fixed: dict) -> tuple[dict, callable]:
    """Hold some parameters at fixed values.

    Returns the problem without the parameters named in ``fixed`` and a model
    that takes the smaller sample. Use it with :func:`run` to test what
    :meth:`Result.fewer_parameters` projects.
    """
    names = list(problem["names"])
    keep = [i for i, nm in enumerate(names) if nm not in fixed]
    reduced = {**problem, "num_vars": len(keep)}
    for key in ("names", "bounds", "dists", "groups"):
        if problem.get(key) is not None:
            reduced[key] = [problem[key][i] for i in keep]

    def reduced_model(X):
        X = np.asarray(X, dtype=float)
        full = np.empty((len(X), len(names)))
        full[:, keep] = X
        for nm, value in fixed.items():
            full[:, names.index(nm)] = value
        return model(full)

    return reduced, reduced_model


@dataclass
class Result:
    """What the pilot shows, and the sample size that follows from it.

    Attributes:
        tested: Every index and interval half-width measured, by block size and block.
        indices: One row per index: the pilot value, its half-width, and the
            constant ``c`` of ``half-width = c / n**exponent`` with its range.
    """

    problem: dict
    names: list
    n: int
    calc_second_order: bool
    target: float
    conf_level: float
    exponent: float
    sizes: list
    tested: pd.DataFrame
    indices: pd.DataFrame

    def needs(self, target: float | None = None) -> pd.DataFrame:
        """Base samples each index needs for its half-width to reach ``target``.

        ``n_nonzero`` is the number at which the interval would exclude zero, if
        the pilot value of the index is right.
        """
        t = self.target if target is None else target
        d = self.indices.copy()
        for col, c in (("n", "c"), ("n_lo", "c_lo"), ("n_hi", "c_hi")):
            d[col] = (d[c] / t) ** (1 / self.exponent)
        with np.errstate(divide="ignore"):
            d["n_nonzero"] = (d["c"] / d["value"].abs()) ** (1 / self.exponent)
        return d

    def by_order(self, target: float | None = None, keep: list | None = None) -> pd.DataFrame:
        """The widest interval of each order and the base samples it needs."""
        d = self.needs(target)
        if keep is not None:
            d = d[d["p1"].isin(keep) & (d["p2"].isin(keep) | (d["p2"] == ""))]
        out = d.groupby("order", sort=False).agg(
            halfwidth=("halfwidth", "max"),
            c=("c", "max"),
            c_lo=("c_lo", "max"),
            c_hi=("c_hi", "max"),
            n=("n", "max"),
            n_lo=("n_lo", "max"),
            n_hi=("n_hi", "max"),
            exponent_fit=("exponent_fit", "median"),
            block_ratio=("block_ratio", "median"),
        )
        out.insert(0, "worst", d.loc[d.groupby("order", sort=False)["c"].idxmax()].set_index("order")["label"])
        return out

    def runs(self, target: float | None = None, keep: list | None = None) -> pd.DataFrame:
        """Model runs needed, for first and total order alone and with second order.

        ``n_pow2`` is the base sample size to give SALib, and ``runs`` the model
        runs it costs. ``n_pow2_hi`` is the size that covers the top of the range.
        ``runs_lo`` and ``runs_hi`` are the range before rounding.
        """
        d = self.by_order(target, keep)
        k = len(self.names) if keep is None else len(keep)
        designs = [(FIRST_TOTAL, ["S1", "ST"], k + 2)]
        if self.calc_second_order and k >= 2:
            designs.append((SECOND, ["S1", "ST", "S2"], 2 * k + 2))
        rows = []
        for name, orders, per in designs:
            sub = d[d.index.isin(orders)]
            n, lo, hi = sub["n"].max(), sub["n_lo"].max(), sub["n_hi"].max()
            rows.append(
                {
                    "design": name,
                    "parameters": k,
                    "runs_per_base_sample": per,
                    "c": sub["c"].max(),
                    "n": n,
                    "n_lo": lo,
                    "n_hi": hi,
                    "n_pow2": _pow2(n),
                    "n_pow2_hi": _pow2(hi),
                    "runs": _pow2(n) * per,
                    "runs_lo": lo * per,
                    "runs_hi": hi * per,
                }
            )
        return pd.DataFrame(rows)

    def fewer_parameters(self, target: float | None = None, drop: list | None = None) -> pd.DataFrame:
        """Model runs needed if parameters are left out, one more at each step.

        Parameters are dropped least influential first (smallest total-order
        index in the pilot), or in the order given by ``drop``. The projection
        assumes a dropped parameter matters little, so that fixing it leaves the
        other indices and their intervals as they are. ``dropped_ST`` is the sum
        of the total-order indices dropped so far. The larger it is, the less
        the projection can be trusted: test it with :func:`fix` and :func:`run`.
        """
        st = self.indices[self.indices["order"] == "ST"].set_index("p1")["value"]
        order = list(drop) if drop is not None else list(st.sort_values().index)
        fewest = 2 if self.calc_second_order else 1
        frames = []
        for k in range(len(order) + 1):
            keep = [nm for nm in self.names if nm not in order[:k]]
            if len(keep) < fewest:
                break
            r = self.runs(target, keep)
            r.insert(2, "dropped", order[k - 1] if k else "")
            r.insert(3, "dropped_ST", float(st[order[:k]].sum()))
            frames.append(r)
        return pd.concat(frames, ignore_index=True)

    def summary(self, target: float | None = None) -> str:
        """The result as text."""
        t = self.target if target is None else target
        d, e = len(self.names), self.exponent
        per = 2 * d + 2 if self.calc_second_order else d + 2
        f = lambda x: "inf" if not np.isfinite(x) else f"{ceil(x):,}"  # noqa: E731
        need = self.needs(t)
        lines = [
            f"Pilot: {self.n:,} base samples, {d} parameters, {self.n * per:,} model runs.",
            f"Target: {self.conf_level:.0%} intervals no wider than ±{t:g}.",
            "",
            f"{'Order':<13}{'Widest interval':<24}{'Now':>7}  {'Base samples needed (range)':<34}"
            f"{'Slope':>7}{'Blocks':>8}",
        ]
        for o, r in self.by_order(t).iterrows():
            lines.append(
                f"{ORDER_NAMES[o]:<13}{str(r['worst'])[:22]:<24}{r['halfwidth']:>7.3f}  "
                f"{f(r['n']) + ' (' + f(r['n_lo']) + ' to ' + f(r['n_hi']) + ')':<34}"
                f"{-r['exponent_fit']:>7.2f}{r['block_ratio']:>8.2f}"
            )
        lines += [
            "",
            f"Slope is the fitted exponent of half-width against base samples; {-e:g} is assumed.",
            "Blocks is the spread of an index between blocks over its bootstrap half-width;",
            "below 1, the bootstrap intervals are wider than the spread they describe.",
            "",
        ]
        for _, r in self.runs(t).iterrows():
            more = r["n_pow2_hi"] > r["n_pow2"]
            lines.append(
                f"{r['design'].capitalize()}: use n = {r['n_pow2']:,} base samples, {r['runs']:,} model runs. "
                f"Range of n: {f(r['n_lo'])} to {f(r['n_hi'])}"
                + (f", so n = {r['n_pow2_hi']:,} may be needed." if more else ".")
            )
        clear = need["halfwidth"] < need["value"].abs()
        will = need["c"] / self.runs(t)["n_pow2"].iloc[-1] ** e < need["value"].abs()
        lines += [
            "",
            f"Indices distinguishable from zero: {int(clear.sum())} of {len(need)} in the pilot, "
            f"{int(will.sum())} expected at that sample size.",
            "",
            "With fewer parameters, dropping the least influential first:",
            f"{'Kept':<6}{'Dropped':<18}{'Sum of dropped ST':>18}  {'Design':<24}{'n':>8}{'Model runs':>13}",
        ]
        fewer = self.fewer_parameters(t)
        for _, r in fewer.iterrows():
            lines.append(
                f"{r['parameters']:<6}{str(r['dropped'])[:16]:<18}{r['dropped_ST']:>18.3f}  "
                f"{r['design']:<24}{r['n_pow2']:>8,}{r['runs']:>13,}" + (" *" if r["dropped_ST"] > t else "")
            )
        if (fewer["dropped_ST"] > t).any():
            lines += [
                f"* The dropped parameters have total-order indices that sum to more than {t:g}. Fixing them",
                "  would change the other indices, so test these rows with a new pilot (see fix).",
            ]
        return "\n".join(lines)

    def plot(self, ax=None):
        """One panel for each order and one for fewer parameters. Returns the axes."""
        import matplotlib.pyplot as plt

        from .plotting import parameters, scaling

        orders = list(self.by_order().index)
        if ax is None:
            k = len(orders) + 1
            _, ax = plt.subplots(1, k, figsize=(4 * k, 3.6), layout="constrained")
        for order, a in zip(orders, ax):
            scaling(self, order, a)
        parameters(self, ax[-1])
        return ax
