# SAconfidence

How many model runs do Sobol sensitivity indices need? SAconfidence estimates
that from a small pilot, using [SALib](https://salib.readthedocs.io).

The half-width of the confidence interval on a Sobol index falls as
`1 / sqrt(n)` with the number of base samples `n`. A pilot of a few hundred base
samples measures the constant `c` in `half-width = c / sqrt(n)`. Then
`n = (c / target)**2` base samples give intervals as narrow as the target.

This is a draft (version 0.1.0) and is not on PyPI. Install it with
`pip install -e .`.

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
intervals should reach. For first-order and total-order indices only, pass
`calc_second_order=False` to both functions.

The pilot is not wasted: `sac.sample(problem, 4096)` starts with the rows of
`sac.sample(problem, 256)`.

## Output

`python examples/sobol_g.py` runs the Sobol G function with eight parameters. It
prints:

```text
Pilot of 256 base samples, 4,608 model runs. Target half-width 0.05.

Widest interval of each order, and the base samples n it needs:
         label  halfwidth  slope     n  n_lo  n_hi
order                                             
ST          x1      0.167 -0.408 2,868 1,503 5,469
S1          x1      0.143 -0.465 2,108 1,250 3,557
S2     x1 × x2      0.176 -0.517 3,159 2,140 4,662

Model runs needed, as the least influential parameters are left out:
 parameters dropped  dropped_ST                design     n  n_lo  n_hi n_pow2   runs
          8               0.000 first and total order 2,868 1,503 5,469  4,096 40,960
          8               0.000     with second order 3,159 2,140 5,469  4,096 73,728
          7      x7       0.000 first and total order 2,868 1,503 5,469  4,096 36,864
          7      x7       0.000     with second order 3,159 2,140 5,469  4,096 65,536
          6      x6       0.000 first and total order 2,868 1,503 5,469  4,096 32,768
          6      x6       0.000     with second order 3,159 2,140 5,469  4,096 57,344
          5      x5       0.000 first and total order 2,868 1,503 5,469  4,096 28,672
          5      x5       0.000     with second order 3,159 2,140 5,469  4,096 49,152
          4      x8       0.000 first and total order 2,868 1,503 5,469  4,096 24,576
          4      x8       0.000     with second order 3,159 2,140 5,469  4,096 40,960
          3      x4       0.011 first and total order 2,868 1,503 5,469  4,096 20,480
          3      x4       0.011     with second order 3,159 2,140 5,469  4,096 32,768
          2      x3       0.041 first and total order 2,868 1,503 5,469  4,096 16,384
          2      x3       0.041     with second order 3,159 2,140 5,469  4,096 24,576
```

The first table is the widest interval of each order: its half-width in the
pilot and the base samples `n` it needs, with a range. `slope` is the fitted
slope of log half-width on log `n`, where -0.5 is assumed.

The second table is the cost. `n_pow2` is `n` rounded up to a power of two, and
`runs` is the model runs that takes. The rows after the first two leave
parameters out, least influential first. That assumes the other indices stay as
they are, which holds while `dropped_ST`, the sum of the total-order indices
dropped, is small.

It draws:

![Figure for the Sobol G function](docs/sobol_g.png)

Each of the first three panels is the widest interval of one order. The boxes
are its half-width in blocks of 32, 64 and 128 base samples inside the pilot.
The points are the whole pilot and `c / sqrt(n)` beyond it, with the range of
`c` as error bars. The horizontal line is the target. The last panel is the
widest interval against model runs when fewer parameters are kept.

`result.indices` has every index and `result.tested` every block analysed.
`result.plot()` returns the axes, and `saconfidence.plotting` has the function
for each panel.

## How well it works

`examples/check_scaling.py` compares the pilot's prediction with the half-width
SALib reports at 4,096 base samples, over 20 seeds of the Ishigami and Sobol G
functions and all three orders.

| Pilot, base samples | Predicted over measured half-width, 5% to 95% | Measured value inside the range |
| --- | --- | --- |
| 64 | 0.68 to 1.37 | 100% |
| 128 | 0.70 to 1.38 | 95 to 100% |
| 256 | 0.73 to 1.28 | 85 to 100% |
| 512 | 0.79 to 1.20 | 80 to 100% |

The sample size goes with the square of the ratio, so a pilot of 256 gives it
within about 0.5 to 1.6 times, and a pilot of 64 within about a factor of two.

`examples/check_fewer_parameters.py` does the same for the projection to fewer
parameters, on the Sobol G function. The ratio is 0.84 to 1.19.

## Limits

- It predicts the bootstrap intervals that SALib reports.
- The range is too narrow for outputs with heavy tails. For the Ishigami
  function it held the measured value in 80 to 90% of seeds with pilots of 256
  and 512, where 95% is intended.
- A pilot needs at least 64 base samples.
- It takes one output at a time. For several, use the largest sample size.
- The projection to fewer parameters has only been tested where the dropped
  parameters matter little.
