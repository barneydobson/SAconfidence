# SAconfidence

How many model runs does your model need to get converged Sobol sensitivity
indices? SAconfidence estimates that from a small pilot, using
[SALib](https://salib.readthedocs.io).

A Sobol index is the share of the variation in a model output that is due to a
parameter: on its own (first order, `S1`), with all its interactions (total
order, `ST`), or through its interaction with one other parameter (second
order, `S2`).

SALib estimates the indices from a sample of model runs, so each has a 95%
confidence interval, such as 0.56 ± 0.08. The number after the ± is the
half-width: the true value is probably within that distance of the estimate.
The indices are converged when every half-width is below a target you choose.

![One index and its confidence interval at four sample sizes](docs/half_width.png)

The sample is built from `n` base samples. Each costs `D + 2` model runs for `D`
parameters, or `2D + 2` if you want second-order indices. The half-width falls
in proportion to `1 / sqrt(n)`, so four times the runs halve it, as in the
figure.

That rule is why a small pilot is enough. A pilot of a few hundred base samples
measures every half-width, and the rule gives the `n` at which the widest one
reaches the target.

This is a draft (version 0.1.0) and is not on PyPI. Install it with
`pip install -e .`. The functions are described in the
[documentation](https://barneydobson.github.io/SAconfidence).

## Use

```python
import saconfidence as sac

problem = {"num_vars": 3, "names": ["x1", "x2", "x3"], "bounds": [[0, 1]] * 3}

X = sac.sample(problem, 256)  # SALib's Sobol sample, 256 base samples
Y = my_model(X)  # one output for each row
result = sac.estimate(problem, Y, target=0.05)

print(result)
result.plot()
```

`problem` is a SALib problem. `target` is the half-width the 95% confidence
intervals should reach.

## Output

`python examples/sobol_g.py` runs the Sobol G function with eight parameters. It
prints:

```text
Pilot of 256 base samples, 4,608 model runs. Target half-width 0.05.

Widest interval of each order, and the base samples n it needs:
         label  halfwidth  slope     n  n_lo  n_hi
order
ST          x1      0.167 -0.408 2,868 1,398 5,880
S1          x1      0.143 -0.465 2,108 1,174 3,787
S2     x1 × x2      0.176 -0.517 3,159 1,693 5,895

Model runs needed, as the least influential parameters are left out:
 parameters dropped  dropped_ST                design     n  n_lo  n_hi n_pow2   runs
          8               0.000 first and total order 2,868 1,398 5,880  4,096 40,960
          8               0.000     with second order 3,159 1,693 5,895  4,096 73,728
          7      x7       0.000 first and total order 2,868 1,398 5,880  4,096 36,864
          7      x7       0.000     with second order 3,159 1,693 5,895  4,096 65,536
          6      x6       0.000 first and total order 2,868 1,398 5,880  4,096 32,768
          6      x6       0.000     with second order 3,159 1,693 5,895  4,096 57,344
          5      x5       0.000 first and total order 2,868 1,398 5,880  4,096 28,672
          5      x5       0.000     with second order 3,159 1,693 5,895  4,096 49,152
          4      x8       0.000 first and total order 2,868 1,398 5,880  4,096 24,576
          4      x8       0.000     with second order 3,159 1,693 5,895  4,096 40,960
          3      x4       0.011 first and total order 2,868 1,398 5,880  4,096 20,480
          3      x4       0.011     with second order 3,159 1,693 5,895  4,096 32,768
          2      x3       0.041 first and total order 2,868 1,398 5,880  4,096 16,384
          2      x3       0.041     with second order 3,159 1,693 5,895  4,096 24,576
```

The first table has a row for each order. `label` is the index with the widest
interval, `halfwidth` is its half-width in the pilot, and `n` is the base
samples that would bring it down to the target, somewhere between `n_lo` and
`n_hi`. That range comes from analysing the pilot eight more times, each with a
different eighth of it left out. `slope` checks the rule: it is measured inside
the pilot and should be near -0.5.

The second table is the cost. Sobol samples should be a power of two, so
`n_pow2` is `n` rounded up to one, and `runs` is the model runs that takes. The
later rows show what leaving parameters out would save, least influential
first. That assumes the other indices do not change, which holds while
`dropped_ST`, the sum of the total-order indices left out, is small.

It draws:

![Figure for the Sobol G function](docs/sobol_g.png)

Each of the first three panels follows the widest interval of one order. The
boxes are its half-width when the pilot is cut into pieces of 32, 64 and 128
base samples, which is how the rule is checked. The points are the whole pilot
and the rule's prediction beyond it, with error bars for how uncertain that is.
The horizontal line is the target. The last panel shows the same prediction
against model runs when fewer parameters are kept.

## How well it works

`examples/check_scaling.py` compares the pilot's prediction with the half-width
SALib reports at 4,096 base samples, over 20 seeds of the Ishigami and Sobol G
functions and all three orders.

| Pilot, base samples | Predicted over measured half-width, 5% to 95% | Measured value inside the range |
| --- | --- | --- |
| 8 | 0.36 to 2.12 | 100% |
| 16 | 0.41 to 1.86 | 90 to 100% |
| 32 | 0.55 to 1.48 | 90 to 100% |
| 64 | 0.68 to 1.37 | 95 to 100% |
| 128 | 0.70 to 1.38 | 90 to 100% |
| 256 | 0.73 to 1.28 | 90 to 100% |
| 512 | 0.79 to 1.20 | 100% |

The sample size goes with the square of the ratio, so a pilot of 256 gives it
within about 0.5 to 1.6 times, a pilot of 64 within about a factor of two, and
a pilot of 8 within about 0.1 to 4.5 times.

Even 8 base samples give a first answer. `python examples/small_pilot.py` takes
the first 8 base samples of the pilot above, 144 model runs, and adds the
half-widths that SALib measures at larger samples as crosses:

![Figure for a pilot of 8 base samples](docs/small_pilot.png)

The prediction follows the crosses, but its range is wide. For the total order
it gives 997 base samples, somewhere between 25 and 40,483, where the pilot of
256 gave 2,868. A pilot this small is not cut into pieces, so it has no boxes.

`examples/check_fewer_parameters.py` does the same for leaving parameters out,
on the Sobol G function. The ratio is 0.84 to 1.19.

## Limits

- It predicts the confidence intervals that SALib reports, which SALib gets by
  resampling the model runs (a bootstrap).
- The range should hold the measured value 95% of the time. For the Ishigami
  function, whose output has heavy tails, it did so in 90% of seeds at some
  pilot sizes.
- A pilot needs at least 8 base samples, and 64 for the boxes and the slope.
  With 8, the total-order half-width of the Ishigami function was predicted a
  third too small.
- It takes one output at a time. For several, use the largest sample size.
- Leaving parameters out has only been tested where they matter little.

## Development

```bash
pip install -e ".[dev,doc]"
pre-commit install
pytest
mkdocs serve
```
