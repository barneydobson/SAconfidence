"""Tests on SALib's analytic test functions. They take a few seconds."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from SALib.analyze import sobol
from SALib.test_functions import Ishigami, Sobol_G

import saconfidence as sac

ISHIGAMI = {"num_vars": 3, "names": ["x1", "x2", "x3"], "bounds": [[-np.pi, np.pi]] * 3}
G = {"num_vars": 8, "names": [f"x{i + 1}" for i in range(8)], "bounds": [[0, 1]] * 8}


@pytest.fixture(scope="module")
def ishigami():
    return sac.run(ISHIGAMI, Ishigami.evaluate, n=256, seed=1)


@pytest.fixture(scope="module")
def g():
    return sac.run(G, Sobol_G.evaluate, n=128, seed=1, num_resamples=100)


def test_sample_is_nested():
    """The block analysis, and reuse of the pilot runs, rely on this."""
    small, large = sac.sample(ISHIGAMI, 64, seed=3), sac.sample(ISHIGAMI, 256, seed=3)
    assert np.array_equal(small, large[: len(small)])


def test_tables(ishigami):
    assert ishigami.n == 256 and ishigami.sizes == [256, 128, 64, 32]
    assert list(ishigami.indices["order"].value_counts()[["S1", "ST", "S2"]]) == [3, 3, 3]
    assert len(ishigami.tested) == 9 * (1 + 2 + 4 + 8)
    ind = ishigami.indices
    assert (ind["c_lo"] < ind["c"]).all() and (ind["c"] < ind["c_hi"]).all()
    assert np.allclose(ind["c"], ind["halfwidth"] * 16)


def test_prediction_against_a_larger_sample(ishigami):
    """A 256-sample pilot predicts the half-widths that SALib reports at 4,096."""
    big = sac.sample(ISHIGAMI, 4096, seed=1)
    s = sobol.analyze(ISHIGAMI, Ishigami.evaluate(big), num_resamples=500, seed=2)
    measured = {"S1": s["S1_conf"].max(), "ST": s["ST_conf"].max(), "S2": np.nanmax(s["S2_conf"])}
    by = ishigami.by_order()
    for order, h in measured.items():
        predicted = by.loc[order, "c"] / 4096**0.5
        assert 0.6 < predicted / h < 1.6, (order, predicted, h)


def test_target_scaling(ishigami):
    a, b = ishigami.needs(0.05), ishigami.needs(0.025)
    assert np.allclose(b["n"], 4 * a["n"])
    runs = ishigami.runs(0.05)
    assert list(runs["runs_per_base_sample"]) == [5, 8]
    assert (runs["runs"] == runs["n_pow2"] * runs["runs_per_base_sample"]).all()
    assert (runs["n_pow2"] >= runs["n"]).all() and (runs["n_pow2"] < 2 * runs["n"]).all()


def test_fewer_parameters(g):
    fp = g.fewer_parameters()
    second = fp[fp["design"] == "with second order"]
    assert list(second["parameters"]) == [8, 7, 6, 5, 4, 3, 2]
    assert second["runs"].is_monotonic_decreasing
    assert second.iloc[0]["runs"] == g.runs().iloc[-1]["runs"]
    # The G function's last four parameters have almost no effect, so they go first.
    assert set(second["dropped"].iloc[1:5]) == {"x5", "x6", "x7", "x8"}
    assert second["dropped_ST"].iloc[4] < 0.05
    custom = g.fewer_parameters(drop=["x1"])
    assert list(custom["parameters"].unique()) == [8, 7]


def test_first_and_total_order_only():
    r = sac.run(ISHIGAMI, Ishigami.evaluate, n=128, calc_second_order=False, seed=1, num_resamples=100)
    assert set(r.indices["order"]) == {"S1", "ST"}
    assert list(r.runs()["design"]) == ["first and total order"]
    assert list(r.fewer_parameters()["parameters"]) == [3, 2, 1]


def test_fix_gives_a_smaller_problem():
    problem, model = sac.fix(G, Sobol_G.evaluate, {"x7": 0.5, "x8": 0.5})
    assert problem["num_vars"] == 6 and problem["names"] == ["x1", "x2", "x3", "x4", "x5", "x6"]
    X = sac.sample(problem, 32, seed=1)
    full = np.column_stack([X, np.full((len(X), 2), 0.5)])
    assert np.allclose(model(X), Sobol_G.evaluate(full))
    assert G["num_vars"] == 8


def test_bad_input():
    with pytest.raises(ValueError, match="multiple"):
        sac.estimate(ISHIGAMI, np.zeros(100))
    with pytest.raises(ValueError, match="at least 64"):
        sac.estimate(ISHIGAMI, np.random.default_rng(0).random(32 * 8))
    y = np.random.default_rng(0).random(64 * 8)
    y[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        sac.estimate(ISHIGAMI, y)


def test_summary_and_plot(g):
    text = g.summary()
    assert "Pilot: 128 base samples, 8 parameters, 2,304 model runs." in text
    assert "With second order: use n =" in text
    assert len(g.plot()) == 4


def test_plot_on_given_axes(g):
    from matplotlib import pyplot as plt

    from saconfidence.plotting import parameters, scaling

    _, ax = plt.subplots(1, 2)
    assert scaling(g, "S2", ax[0]) is ax[0] and len(ax[0].lines) > 1
    assert parameters(g, ax[1], lines=3) is ax[1] and len(ax[1].get_legend().get_texts()) == 3
