# SAconfidence

How many model runs do Sobol sensitivity indices need? SAconfidence answers that
from a small pilot.

You give it a [SALib](https://salib.readthedocs.io) problem and the model output
for a small SALib Sobol sample. It reports the sample size at which the
confidence intervals of the first-order, total-order and second-order indices
are as narrow as you ask, and how that cost falls if you leave parameters out.

This is a draft (version 0.1.0). It is not on PyPI.

## Why a small pilot is enough

The half-width of a confidence interval on a Sobol index falls as `1 / sqrt(n)`
with the number of base samples `n`:

```text
half-width = c / sqrt(n)
```

A pilot of a few hundred base samples measures `c`. The sample size for a target
half-width is then `n = (c / target)**2`. The tool also checks the scaling inside
the pilot and puts a range on `c`.

## Install

```bash
pip install -e .
```

It needs SALib, numpy, scipy, pandas and matplotlib.

## Use

With a model that takes the sample as an array, one row per run, and returns one
output per row:

```python
import saconfidence as sac

problem = {"num_vars": 3, "names": ["x1", "x2", "x3"], "bounds": [[0, 1]] * 3}

result = sac.run(problem, my_model, n=256, target=0.05)
print(result.summary())
result.plot(path="pilot.png")
```

If the model runs somewhere else, make the sample, run it, and pass the output:

```python
X = sac.sample(problem, n=256)  # SALib's Sobol sample: 256 * (2 * 3 + 2) rows
Y = ...  # one model output per row of X, in the same order
result = sac.estimate(problem, Y, target=0.05)
```

`sample` is `SALib.sample.sobol.sample` with scrambling and a seed. Output from
your own SALib Sobol sample works too. The problem dictionary is SALib's,
including `dists` and `groups`.

`target` is the half-width you want the 95% intervals to reach. At ±0.05, every
index larger than 0.05 is distinguishable from zero.

The pilot is not wasted. With the same seed the sample is nested:
`sac.sample(problem, 4096)` starts with the rows of `sac.sample(problem, 256)`,
so the pilot runs are the first runs of the full sample. Once the full sample
has run, `estimate` on its output shows whether the target was met.

Use `calc_second_order=False` in `sample`, `run` and `estimate` if you only want
first-order and total-order indices. A base sample then costs `D + 2` runs
instead of `2D + 2`.

## What you get

`python examples/sobol_g.py` runs the Sobol G function with eight parameters, of
which four hardly matter. It prints:

```text
Pilot: 256 base samples, 8 parameters, 4,608 model runs.
Target: 95% intervals no wider than ±0.05.

Order        Widest interval             Now  Base samples needed (range)         Slope  Blocks
First order  x1                        0.127  1,656 (1,040 to 2,638)              -0.47    0.61
Total order  x1                        0.147  2,199 (1,193 to 4,057)              -0.47    0.56
Second order x1 × x2                   0.176  3,160 (2,138 to 4,669)              -0.45    0.93

Slope is the fitted exponent of half-width against base samples; -0.5 is assumed.
Blocks is the spread of an index between blocks over its bootstrap half-width;
below 1, the bootstrap intervals are wider than the spread they describe.

First and total order: use n = 4,096 base samples, 40,960 model runs. Range of n: 1,193 to 4,057.
With second order: use n = 4,096 base samples, 73,728 model runs. Range of n: 2,138 to 4,669, so n = 8,192 may be needed.

Indices distinguishable from zero: 11 of 44 in the pilot, 20 expected at that sample size.

With fewer parameters, dropping the least influential first:
Kept  Dropped            Sum of dropped ST  Design                         n   Model runs
8                                    0.000  first and total order      4,096       40,960
8                                    0.000  with second order          4,096       73,728
7     x7                             0.000  first and total order      4,096       36,864
7     x7                             0.000  with second order          4,096       65,536
6     x6                             0.000  first and total order      4,096       32,768
6     x6                             0.000  with second order          4,096       57,344
5     x5                             0.000  first and total order      4,096       28,672
5     x5                             0.000  with second order          4,096       49,152
4     x8                             0.000  first and total order      4,096       24,576
4     x8                             0.000  with second order          4,096       40,960
3     x4                             0.011  first and total order      4,096       20,480
3     x4                             0.011  with second order          4,096       32,768
2     x3                             0.041  first and total order      4,096       16,384
2     x3                             0.041  with second order          4,096       24,576
```

and draws:

![Result for the Sobol G function](docs/sobol_g.png)

The top row has one panel for each order, for the index with the widest
interval. The blue boxes are the half-widths measured in the pilot: the pilot is
cut into blocks of 32, 64 and 128 base samples and each block is analysed on its
own. The square is the whole pilot. The orange line is `c / sqrt(n)` beyond the
pilot, with the range of `c` as error bars. The black diamond is the sample size
that meets the target, with its range. The dashed line is the scaling of the
median index, which shows how much the widest index costs.

The bottom row shows the largest indices with their intervals at each sample
size, how the widest interval falls with model runs for different numbers of
parameters, and the model runs needed against the number of parameters kept.

The same numbers are available as tables:

| Call | Gives |
| --- | --- |
| `result.summary()` | The text above |
| `result.plot()` | The figure above |
| `result.by_order()` | The widest interval of each order and the base samples it needs |
| `result.runs()` | Model runs needed, for first and total order alone and with second order |
| `result.needs()` | Base samples each index needs, and the number at which it would exclude zero |
| `result.fewer_parameters()` | Model runs needed as parameters are left out |
| `result.indices`, `result.tested` | Every index, half-width and constant; every block analysed |

Each of these takes another `target` without any rerunning, for example
`result.summary(target=0.02)`.

## Fewer parameters

A base sample costs `2D + 2` runs with second order and `D + 2` without, so
leaving out a parameter saves runs. It also removes that parameter's indices,
which matters if one of them had the widest interval.

`fewer_parameters()` drops parameters least influential first, by the pilot's
total-order index, or in the order you give with `drop=[...]`. It assumes that
fixing a parameter that matters little leaves the other indices and their
intervals as they are. `dropped_ST`, the sum of the total-order indices dropped,
says how far to trust that. Rows where it exceeds the target are marked in the
summary.

To test a projection, hold the parameters fixed and run a new pilot:

```python
fewer, model = sac.fix(problem, my_model, {"x7": 0.5, "x8": 0.5})
print(sac.run(fewer, model, n=256).summary())
```

The example does this for six parameters:

```text
Projected from the pilot of eight parameters, base samples needed:
         worst     n  n_lo  n_hi
order                           
S1          x1 1,656 1,040 2,638
ST          x1 2,199 1,193 4,057
S2     x1 × x2 3,160 2,138 4,669

New pilot of six parameters:
         worst     n  n_lo  n_hi
order                           
S1          x1 1,702 1,295 2,237
ST          x1 1,896 1,465 2,454
S2     x1 × x2 4,940 3,054 7,991
```

The two ranges for second order overlap, but one rounds up to 4,096 base samples
and the other to 8,192. When a range crosses a power of two, as the summary
notes, plan for the larger one or run the smaller one and check.

## How it works

1. The pilot output is analysed with `SALib.analyze.sobol.analyze`, whole and in
   disjoint blocks of half, a quarter and an eighth of its size. Blocks smaller
   than 32 base samples are not used.
2. For each index, `c` is the bootstrap half-width of the whole pilot times
   `sqrt(n)`.
3. The spread of `c` between blocks of the same size, scaled to the size of the
   whole pilot, gives the range of `c`.
4. The slope of half-width against block size is fitted and reported as a check
   on the `1 / sqrt(n)` assumption.
5. The base samples needed are `(c / target)**2` for the index with the largest
   `c` in each order, rounded up to a power of two, times the runs per base
   sample.

Analysing a pilot of 256 base samples takes about a second for 20 parameters
with second order.

## How well it works

`python examples/check_scaling.py` compares the prediction from a pilot with the
half-width that SALib reports at 4,096 base samples, for 20 seeds of the
Ishigami function (3 parameters) and the Sobol G function (8 parameters). The
table is the predicted half-width of the widest interval over the measured one,
for a pilot of 256 base samples. The last column is how often the measured value
fell inside the stated range.

| Function | Order | 5% | Median | 95% | Inside range |
| --- | --- | --- | --- | --- | --- |
| Ishigami | First | 0.91 | 1.02 | 1.15 | 100% |
| Ishigami | Total | 0.75 | 0.98 | 1.26 | 80% |
| Ishigami | Second | 0.71 | 0.96 | 1.17 | 85% |
| Sobol G | First | 0.91 | 1.00 | 1.07 | 100% |
| Sobol G | Total | 0.89 | 0.99 | 1.08 | 100% |
| Sobol G | Second | 0.90 | 1.01 | 1.11 | 100% |

The sample size needed goes with the square of these ratios. By pilot size, over
both functions and all three orders:

| Pilot, base samples | Predicted over measured half-width, 5% to 95% | Sample size needed is within | Inside range |
| --- | --- | --- | --- |
| 64 | 0.67 to 1.49 | 0.45 to 2.2 times | 100% |
| 128 | 0.70 to 1.40 | 0.49 to 2.0 times | 95 to 100% |
| 256 | 0.71 to 1.26 | 0.50 to 1.6 times | 80 to 100% |
| 512 | 0.76 to 1.23 | 0.58 to 1.5 times | 65 to 100% |

So a pilot of 64 base samples gives the sample size within about a factor of
two, and 256 is a reasonable default. The medians are 0.88 to 1.04 at every
pilot size.

`python examples/check_fewer_parameters.py` tests the projection to fewer
parameters on the Sobol G function, where the parameters dropped matter little.
A pilot of eight parameters, projected to six, four, three and two, predicts the
half-width measured at 4,096 base samples with the others held fixed: the median
ratio is 0.96 to 1.02, and the 5% to 95% range is 0.84 to 1.18.

## Limits

- It predicts the intervals SALib will report, which are bootstrap intervals.
  The `Blocks` column compares them with the spread of the index between
  blocks. Below 1, the intervals are wider than the spread they describe.
- The `1 / sqrt(n)` scaling is assumed. The fitted slope is there to check it.
  In the example above it is -0.45 to -0.47.
- The range on the sample size is approximate. For outputs with heavy tails it
  is too narrow: for the total-order indices of the Ishigami function, with
  pilots of 256 and 512 base samples, it held the measured value in 80% and 65%
  of seeds, not 95%.
- A pilot needs at least 64 base samples, and should be a power of two.
- One output at a time. For several outputs, call `estimate` for each and use
  the largest sample size.
- Model output must be finite. Replace or rerun failed runs first.
- The projection to fewer parameters assumes the dropped parameters matter
  little. It has only been tested on a function where that is true.

## Development

```bash
pip install -e ".[dev]"
```

```bash
pytest
```
