"""Tests on SALib's analytic test functions. They take a few seconds."""

import dataclasses

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from SALib.analyze import sobol
from SALib.test_functions import Ishigami, Sobol_G

import saconfidence as sac
from saconfidence.plotting import parameters, scaling

ISHIGAMI = {"num_vars": 3, "names": ["x1", "x2", "x3"], "bounds": [[-np.pi, np.pi]] * 3}
G = {"num_vars": 8, "names": [f"x{i + 1}" for i in range(8)], "bounds": [[0, 1]] * 8}


@pytest.fixture(scope="module")
def ishigami():
    return sac.estimate(ISHIGAMI, Ishigami.evaluate(sac.sample(ISHIGAMI, 256, seed=1)), seed=1)


@pytest.fixture(scope="module")
def g():
    return sac.estimate(G, Sobol_G.evaluate(sac.sample(G, 128, seed=1)), num_resamples=100, seed=1)


def test_sample_is_nested():
    """The block analysis, and reuse of the pilot runs, rely on this."""
    small, large = sac.sample(ISHIGAMI, 64, seed=3), sac.sample(ISHIGAMI, 256, seed=3)
    assert np.array_equal(small, large[: len(small)])


def test_same_seed_same_result():
    """SALib ignores a seed of 0, so the default seed must not reach it as 0."""
    Y = Ishigami.evaluate(sac.sample(ISHIGAMI, 64))
    assert np.array_equal(sac.sample(ISHIGAMI, 64), sac.sample(ISHIGAMI, 64))
    assert sac.estimate(ISHIGAMI, Y).indices.equals(sac.estimate(ISHIGAMI, Y).indices)


def test_tables(ishigami):
    assert ishigami.n == 256 and set(ishigami.tested["size"]) == {256, 128, 64, 32}
    assert len(ishigami.tested) == 9 * (1 + 2 + 4 + 8)
    ind = ishigami.indices
    assert list(ind["order"].value_counts()[["ST", "S1", "S2"]]) == [3, 3, 3]
    assert (ind["c_lo"] < ind["c"]).all() and (ind["c"] < ind["c_hi"]).all()
    assert np.allclose(ind["c"], ind["halfwidth"] * 16)


def test_prediction_against_a_larger_sample(ishigami):
    """A 256-sample pilot predicts the half-widths that SALib reports at 4,096."""
    big = sac.sample(ISHIGAMI, 4096, seed=1)
    s = sobol.analyze(ISHIGAMI, Ishigami.evaluate(big), num_resamples=500, seed=2)
    measured = {"S1": s["S1_conf"].max(), "ST": s["ST_conf"].max(), "S2": np.nanmax(s["S2_conf"])}
    widest = ishigami.widest()
    for order, h in measured.items():
        predicted = widest.loc[order, "c"] / 4096**0.5
        assert 0.6 < predicted / h < 1.6, (order, predicted, h)


def test_target_and_runs(ishigami):
    half = dataclasses.replace(ishigami, target=ishigami.target / 2)
    assert np.allclose(half.widest()["n"], 4 * ishigami.widest()["n"])
    runs = ishigami.runs().iloc[:2]
    assert list(runs["design"]) == ["first and total order", "with second order"]
    assert list(runs["runs"] / runs["n_pow2"]) == [5, 8]
    assert (runs["n_pow2"] >= runs["n"]).all() and (runs["n_pow2"] < 2 * runs["n"]).all()


def test_fewer_parameters(g):
    runs = g.runs()
    second = runs[runs["design"] == "with second order"]
    assert list(second["parameters"]) == [8, 7, 6, 5, 4, 3, 2]
    assert second["runs"].is_monotonic_decreasing
    # The G function's last four parameters have almost no effect, so they go first.
    assert set(second["dropped"].iloc[1:5]) == {"x5", "x6", "x7", "x8"}
    assert second["dropped_ST"].iloc[4] < 0.05
    assert list(g.runs(drop=["x1"])["parameters"].unique()) == [8, 7]
    assert "x1" not in " ".join(g.widest(keep=G["names"][1:])["label"])


def test_first_and_total_order_only():
    Y = Ishigami.evaluate(sac.sample(ISHIGAMI, 128, calc_second_order=False, seed=1))
    r = sac.estimate(ISHIGAMI, Y, calc_second_order=False, num_resamples=100, seed=1)
    assert set(r.indices["order"]) == {"S1", "ST"}
    assert list(r.runs()["parameters"]) == [3, 2, 1] and set(r.runs()["design"]) == {"first and total order"}
    assert len(r.plot()) == 3


def test_groups():
    problem = {**ISHIGAMI, "groups": ["a", "a", "b"]}
    r = sac.estimate(problem, Ishigami.evaluate(sac.sample(problem, 64, seed=1)), num_resamples=100, seed=1)
    assert r.names == ["a", "b"] and list(r.indices["label"]) == ["a", "b", "a", "b", "a × b"]


def test_bad_input():
    rng = np.random.default_rng(0)
    nan = rng.random(64 * 8)
    nan[3] = np.nan
    for Y in (np.zeros(100), rng.random(4 * 8), nan):
        with pytest.raises(ValueError, match="at least 8 base samples of 8 runs"):
            sac.estimate(ISHIGAMI, Y)


def test_small_pilots():
    """A pilot of 16 is cut into two blocks of 8. A pilot of 8 is not cut, so it has no boxes and no slope."""
    Y = Ishigami.evaluate(sac.sample(ISHIGAMI, seed=1))
    assert list(sac.estimate(ISHIGAMI, Y, seed=1).tested["size"].value_counts()[[16, 8]]) == [9, 18]
    r = sac.estimate(ISHIGAMI, Y[: 8 * 8], seed=1)
    assert set(r.tested["size"]) == {8} and r.indices["slope"].isna().all()
    w = r.widest()
    assert (0 < w["n_lo"]).all() and (w["n_lo"] < w["n"]).all() and (w["n"] < w["n_hi"]).all()
    assert np.isfinite(w["n_hi"]).all() and len(r.plot()) == 4


def test_print_and_plot(g):
    text = str(g)
    assert text.startswith("Pilot of 128 base samples, 2,304 model runs. Target half-width 0.05.")
    assert "with second order" in text
    assert len(g.plot()) == 4


def test_plot_on_given_axes(g):
    _, ax = plt.subplots(1, 2)
    assert scaling(g, "S2", ax[0]) is ax[0] and len(ax[0].lines) > 1
    assert parameters(g, ax[1], lines=3) is ax[1] and len(ax[1].get_legend().get_texts()) == 3
