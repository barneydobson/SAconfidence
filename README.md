# SAconfidence

_Don't be the person who doesn't check their error bars..._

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

![One index and its confidence interval at four sample sizes](https://raw.githubusercontent.com/barneydobson/SAconfidence/main/docs/half_width.png)

The sample is built from `n` base samples. Each costs `D + 2` model runs for `D`
parameters, or `2D + 2` if you want second-order indices. The half-width falls
in proportion to `1 / sqrt(n)`, so four times the runs halve it, as in the
figure.

That rule is why a tiny pilot is enough. A pilot of 16 base samples measures
every half-width, and the rule gives the `n` at which the widest one reaches
the target.

This is a draft. Install it with `pip install saconfidence`. The functions are
described in the [documentation](https://barneydobson.github.io/SAconfidence).

## Use

```python
import saconfidence as sac

problem = {"num_vars": 3, "names": ["x1", "x2", "x3"], "bounds": [[0, 1]] * 3}

X = sac.sample(problem, 16)  # SALib's Sobol sample, 16 base samples
Y = my_model(X)  # one output for each row
result = sac.estimate(problem, Y, target=0.05)

print(result)
result.plot()
```

`problem` is a SALib problem. `target` is the half-width the 95% confidence
intervals should reach.

## Output

`python examples/sobol_g.py` takes a pilot of 16 base samples of the Sobol G
function with eight parameters. It prints:

```text
Pilot of 16 base samples, 288 model runs. Target half-width 0.05.

Widest interval of each order, and the base samples n it needs:
         label  halfwidth  slope     n  n_lo   n_hi
order
ST          x1      0.625 -0.449 2,497   452 13,808
S1          x1      0.555 -0.568 1,970   354 10,973
S2     x1 × x2      1.154 -0.773 8,527 1,744 41,698

Model runs needed, as the least influential parameters are left out:
 parameters dropped  dropped_ST                design     n  n_lo   n_hi n_pow2    runs
          8               0.000 first and total order 2,497   452 13,808  4,096  40,960
          8               0.000     with second order 8,527 1,744 41,698 16,384 294,912
          7      x8       0.000 first and total order 2,497   452 13,808  4,096  36,864
          7      x8       0.000     with second order 8,527 1,744 41,698 16,384 262,144
          6      x7       0.000 first and total order 2,497   452 13,808  4,096  32,768
          6      x7       0.000     with second order 8,527 1,744 41,698 16,384 229,376
          5      x6       0.000 first and total order 2,497   452 13,808  4,096  28,672
          5      x6       0.000     with second order 8,527 1,744 41,698 16,384 196,608
          4      x5       0.000 first and total order 2,497   452 13,808  4,096  24,576
          4      x5       0.000     with second order 8,527 1,744 41,698 16,384 163,840
          3      x4       0.012 first and total order 2,497   452 13,808  4,096  20,480
          3      x4       0.012     with second order 8,527 1,744 41,698 16,384 131,072
          2      x3       0.042 first and total order 2,497   452 13,808  4,096  16,384
          2      x3       0.042     with second order 8,527 1,744 41,698 16,384  98,304
```

The first table has a row for each order. `label` is the index with the widest
interval, `halfwidth` is its half-width in the pilot, and `n` is the base
samples that would bring it down to the target, somewhere between `n_lo` and
`n_hi`. That range comes from analysing the pilot eight more times, each with a
different eighth of it left out. `slope` checks the rule: it is measured inside
the pilot and should be near -0.5, though a small pilot measures it roughly.

The second table is the cost. Sobol samples should be a power of two, so
`n_pow2` is `n` rounded up to one, and `runs` is the model runs that takes. The
later rows show what leaving parameters out would save, least influential
first. That assumes the other indices do not change, which holds while
`dropped_ST`, the sum of the total-order indices left out, is small.

It draws:

![Figure for the Sobol G function](https://raw.githubusercontent.com/barneydobson/SAconfidence/main/docs/sobol_g.png)

Each of the first three panels follows the widest interval of one order. The
boxes are its half-width inside the pilot: in the two halves (8 base samples)
and in the whole pilot (16), where the whiskers show how uncertain it is. The
points are the rule's prediction beyond the pilot, with the same uncertainty as
error bars. The horizontal line is the target. The last panel shows the same
prediction against model runs when fewer parameters are kept.

### Disappointed?

Global sensitivity analysis is expensive. However, just because a half-width
is not below 5%, it doesn't mean you can't say with confidence that something is
sensitive. `x1` [above](#saconfidence) is still greater than 0 even with the a
large half-width: _no more runs needed!_

## How well it works

`python examples/sobol_g_measured.py` draws the first three panels again and
adds, as crosses, the widest half-width that SALib measures as the sample grows
to 4,096 base samples:

![The same panels with the measured half-widths](https://raw.githubusercontent.com/barneydobson/SAconfidence/main/docs/sobol_g_measured.png)

The crosses follow the prediction and stay inside the error bars.

A larger pilot gives the same answer with narrower error bars. From 16 base
samples the total order needs 2,497, somewhere between 452 and 13,808. From 256
it needs 2,868, somewhere between 1,398 and 5,880.

`examples/check_scaling.py` compares the prediction with the half-width
measured at 4,096 base samples, over 20 seeds of the Ishigami and Sobol G
functions.

| Pilot, base samples | Predicted over measured half-width, 5% to 95% |
| --- | --- |
| 8 | 0.36 to 2.12 |
| 16 | 0.41 to 1.86 |
| 64 | 0.68 to 1.37 |
| 256 | 0.73 to 1.28 |

The sample size goes with the square of the ratio, so a pilot of 16 gives it
within about 0.2 to 3.5 times, and a pilot of 256 within about 0.5 to 1.6
times.

## Limits

- It predicts the confidence intervals that SALib reports, which SALib gets by
  resampling the model runs (a bootstrap).
- The error bars should hold the measured value 95% of the time. For the
  Ishigami function, whose output has heavy tails, they did so in 90% of seeds
  at some pilot sizes.
- A pilot needs at least 8 base samples. With 8 or 16, the total-order
  half-width of the Ishigami function was predicted too small: by a third with
  8 and a fifth with 16.
- It takes one output at a time. For several, use the largest sample size.
- Leaving parameters out has only been tested where they matter little. There,
  `examples/check_fewer_parameters.py` gives a predicted over measured
  half-width of 0.84 to 1.19, from a pilot of 256.

## Development

```bash
pip install -e ".[dev,doc]"
pre-commit install
pytest
mkdocs serve
```
