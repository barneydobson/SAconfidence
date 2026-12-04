"""How many model runs do Sobol indices need? Estimated from a small pilot.

The half-width of the confidence interval on a Sobol index falls as
``1 / sqrt(n)`` with the number of base samples ``n``. A pilot measures the
constant ``c`` in ``half-width = c / sqrt(n)``, and ``n = (c / target)**2``
base samples then give intervals as narrow as the target.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from SALib.analyze import sobol as _analyze
from SALib.sample import sobol as _sample
from scipy import stats

ORDER_NAMES = {"ST": "Total order", "S1": "First order", "S2": "Second order"}
MIN_BLOCK = 8  # the smallest block of base samples that is analysed
GROUPS = 8  # the pilot is analysed with each eighth left out, so it needs this many base samples


def sample(problem, n=16, calc_second_order=True, seed=0):
    """Draw the pilot sample: SALib's scrambled Sobol sample.

    With one seed, a larger sample starts with the rows of a smaller one, so
    the pilot runs are the first runs of the full sample.

    Parameters
    ----------
    problem : dict
        A SALib problem.
    n : int
        Number of base samples, a power of two.
    calc_second_order : bool
        Include the runs that second-order indices need.
    seed : int
        Seed of the sample.

    Returns
    -------
    numpy.ndarray
        One row for each model run: ``n * (2D + 2)`` rows for ``D`` parameters,
        or ``n * (D + 2)`` without second order.
    """
    return _sample.sample(problem, n, calc_second_order=calc_second_order, scramble=True, seed=seed)


def estimate(problem, Y, target=0.05, calc_second_order=True, conf_level=0.95, num_resamples=200, seed=0):
    """Estimate the sample size Sobol indices need, from pilot model output.

    The whole pilot gives the constant ``c`` of ``half-width = c / sqrt(n)``.
    Analysing it again with each eighth left out in turn (a jackknife) shows
    how much ``c`` could move, pooled over the indices of an order: its range.
    To check the rule, the pilot is also analysed in disjoint blocks of half,
    a quarter and an eighth of its size, no smaller than 8 base samples.

    Parameters
    ----------
    problem : dict
        A SALib problem.
    Y : array_like
        Model output for a SALib Sobol sample of the problem, in sample order,
        with at least 8 base samples.
    target : float
        The half-width the confidence intervals should reach.
    calc_second_order : bool
        Whether the sample was drawn with second order.
    conf_level : float
        Confidence level of the intervals.
    num_resamples : int
        Bootstrap resamples in each SALib analysis.
    seed : int
        Seed of the bootstrap.

    Returns
    -------
    Result
        Print it for the sample size needed, or call its ``plot``.

    Examples
    --------
    >>> X = sample(problem, 16)
    >>> Y = Ishigami.evaluate(X)
    >>> result = estimate(problem, Y, target=0.05)
    >>> print(result)
    """
    Y = np.asarray(Y, dtype=float).ravel()
    names = list(dict.fromkeys(problem.get("groups") or problem["names"]))
    per = (2 if calc_second_order else 1) * len(names) + 2
    n = Y.size // per
    if Y.size % per or n < GROUPS or not np.isfinite(Y).all():
        raise ValueError(
            f"Y must be finite and hold at least {GROUPS} base samples of {per} runs each. It has {Y.size} values."
        )
    Y = Y.reshape(n, per)

    def analyse(keep, seed):
        """Analyse some of the base samples: order, label, value and half-width of each index."""
        s = _analyze.analyze(
            problem,
            Y[keep].ravel(),
            calc_second_order=calc_second_order,
            num_resamples=num_resamples,
            conf_level=conf_level,
            seed=seed,
        )
        return [
            (df.columns[0], name if isinstance(name, str) else " × ".join(name), value, half)
            for df in s.to_df()
            for name, (value, half) in zip(df.index, df.to_numpy())
        ]

    with np.errstate(all="ignore"):
        rows = []
        sizes = [n] + [n // d for d in (2, 4, 8) if n // d >= MIN_BLOCK]
        for k, m in enumerate(sizes):
            for j in range(n // m):
                block = slice(j * m, (j + 1) * m)
                for order, label, value, half in analyse(block, seed + 1000 * k + j + 1):  # SALib ignores a seed of 0
                    rows.append((order, label, m, j, value, half, half * m**0.5))
        tested = pd.DataFrame(rows, columns=["order", "label", "size", "block", "value", "halfwidth", "c"])
        whole = tested[tested["size"] == n].set_index(["order", "label"])

        # The jackknife: how far the log half-width moves when an eighth of the pilot
        # is left out. One seed, so that the eight analyses share their resamples.
        kept = [np.delete(np.arange(n), g) for g in np.array_split(np.arange(n), GROUPS)]
        log = np.log([[half for *_, half in analyse(rest, seed + 1)] for rest in kept])
        var = pd.Series((GROUPS - 1) * log.var(axis=0), index=whole.index).groupby("order")
        sd = np.sqrt(var.mean() + 0.5 / num_resamples)  # the second term is the noise of the resampling
        spread = np.exp(stats.t.ppf(0.5 + conf_level / 2, (GROUPS - 1) * var.count()) * sd)

        rows = []
        for (order, label), g in tested.groupby(["order", "label"], sort=False):
            g = g[g["c"] > 0]
            slope = np.polyfit(np.log(g["size"]), np.log(g["halfwidth"]), 1)[0] if len(g) > 2 else np.nan
            w, s = whole.loc[(order, label)], spread[order]
            rows.append((order, label, w["value"], w["halfwidth"], w["c"], w["c"] / s, w["c"] * s, slope))
    columns = ["order", "label", "value", "halfwidth", "c", "c_lo", "c_hi", "slope"]
    return Result(names, n, calc_second_order, target, tested, pd.DataFrame(rows, columns=columns))


@dataclass
class Result:
    """What the pilot shows. Print it for the sample size needed.

    Attributes
    ----------
    names : list
        Parameter names, or group names if the problem has groups.
    n : int
        Base samples in the pilot.
    calc_second_order : bool
        Whether the pilot has second order.
    target : float
        The half-width to reach. Set it to ask for another.
    tested : pandas.DataFrame
        Every index in every block analysed.
    indices : pandas.DataFrame
        A row for each index: its value and half-width in the pilot, the
        constant ``c`` with its range, and the fitted slope of log half-width
        on log ``n``, where -0.5 is assumed. A pilot of 8 base samples has no
        slope.
    """

    names: list
    n: int
    calc_second_order: bool
    target: float
    tested: pd.DataFrame
    indices: pd.DataFrame

    def widest(self, keep=None):
        """Find the widest interval of each order and the base samples it needs.

        Parameters
        ----------
        keep : list, optional
            Only look at the indices of these parameters.

        Returns
        -------
        pandas.DataFrame
            A row for each order: the index, its half-width, ``c`` with its
            range, and the base samples ``n`` that reach the target, with
            their range ``n_lo`` to ``n_hi``.
        """
        d = self.indices
        if keep is not None:
            d = d[[set(label.split(" × ")) <= set(keep) for label in d["label"]]]
        g = d.groupby("order", sort=False)
        out = d.loc[g["c"].idxmax()].set_index("order")
        out[["c_lo", "c_hi"]] = g[["c_lo", "c_hi"]].max()
        for end in ("", "_lo", "_hi"):
            out["n" + end] = (out["c" + end] / self.target) ** 2
        return out

    def runs(self, drop=None):
        """Count the model runs needed, with all parameters and with fewer.

        Leaving a parameter out assumes that the other indices and their
        intervals stay as they are. That holds while ``dropped_ST``, the sum of
        the total-order indices left out, is small.

        Parameters
        ----------
        drop : list, optional
            Parameters to leave out, in order. By default the least
            influential goes first, by total-order index in the pilot.

        Returns
        -------
        pandas.DataFrame
            A row for each number of parameters and design: the base samples
            ``n`` with their range, ``n_pow2`` (``n`` rounded up to a power of
            two) and the model ``runs`` that takes.
        """
        st = self.indices[self.indices["order"] == "ST"].set_index("label")["value"]
        drop = list(st.sort_values().index if drop is None else drop)
        designs = [("first and total order", ["ST", "S1"], 1), ("with second order", ["ST", "S1", "S2"], 2)]
        rows = []
        for k in range(len(drop) + 1):
            keep = [name for name in self.names if name not in drop[:k]]
            if len(keep) < 1 + self.calc_second_order:
                break
            w = self.widest(keep)
            row = {"parameters": len(keep), "dropped": drop[k - 1] if k else "", "dropped_ST": st[drop[:k]].sum()}
            for design, orders, mult in designs[: 1 + self.calc_second_order]:
                need = w.loc[orders, ["n", "n_lo", "n_hi"]].max()
                rows.append({**row, "design": design, "per": mult * len(keep) + 2, **need})
        out = pd.DataFrame(rows)
        out["n_pow2"] = 2.0 ** np.ceil(np.log2(out["n"].clip(lower=1)))
        out["runs"] = out["n_pow2"] * out.pop("per")
        return out

    def __str__(self):
        """Return both tables as text."""
        per = (2 if self.calc_second_order else 1) * len(self.names) + 2
        whole = dict.fromkeys(("n", "n_lo", "n_hi", "n_pow2", "runs"), "{:,.0f}".format)
        widest = self.widest()[["label", "halfwidth", "slope", "n", "n_lo", "n_hi"]]
        return (
            f"Pilot of {self.n:,} base samples, {self.n * per:,} model runs. Target half-width {self.target:g}.\n\n"
            "Widest interval of each order, and the base samples n it needs:\n"
            f"{widest.to_string(formatters=whole, float_format='{:.3f}'.format)}\n\n"
            "Model runs needed, as the least influential parameters are left out:\n"
            f"{self.runs().to_string(formatters=whole, float_format='{:.3f}'.format, index=False)}"
        )

    def plot(self, ax=None):
        """Plot the scaling of each order and the effect of fewer parameters.

        Parameters
        ----------
        ax : sequence of matplotlib.axes.Axes, optional
            One axes for each order and one more. Made if not given.

        Returns
        -------
        sequence of matplotlib.axes.Axes
        """
        import matplotlib.pyplot as plt

        from .plotting import parameters, scaling

        orders = list(self.widest().index)
        if ax is None:
            k = len(orders) + 1
            _, ax = plt.subplots(1, k, figsize=(4 * k, 3.6), layout="constrained")
        for order, a in zip(orders, ax):
            scaling(self, order, a)
        parameters(self, ax[-1])
        return ax
