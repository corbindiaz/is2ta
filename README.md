# IS2TA: Iterative Segment-to-Trace Assignment

IS2TA recovers the traces of an analog seismogram from the geometry segments and meanlines produced by SKATE. 

## Installation
### 1. Clone the repository

```bash
git clone https://github.com/corbindiaz/is2ta.git
cd is2ta
```
### 2. Create the environment

From the repository root

```bash
conda env create -f environment.yml
conda activate is2ta
```


## How it works

1. **Meanlines to tracelines.** SKATE meanlines are fixed using `meanline_func`. The fixed meanlines are refit to the nearest data points to give the initial tracelines `F(0)`.
2. **Initial assignment (`F(0)` to `F(1)`).** Each segment is assigned to the closest traceline, short segments are dropped, and segments that conflict on y-values are discarded. Gaps are interpolated.
3. **Iterations (`F(i)` to `F(i+1)`).** Each segment is assigned to the traceline that minimizes `loss_function`. Minute marks are removed, short segments are filtered, and the segments are converted to a trace array, keeping the best y-value wherever segments conflict. Gaps are interpolated so the next iteration starts from a better traceline.

### Outputs

| Output | Description |
|---|---|
| `x_full` | x-values shared by every trace |
| `Y_final` | matrix of y-values, one row per trace, one column per x-value, interpolated
| `Y_obs` | matrix of y-values from the assigned segments of the last iteration, with NaN where no segment data exists |
| `Y_dups` | matrix of y-values that were not assigned to any particular trace |
| `minute_spacing` | detected spacing between minute marks |

## Options

| Parameter | Default | Description |
|---|---|---|
| `iterations` | `1` | Number of assignment passes after the initial assignment. Must be at least 1. The report finds gains from a few iterations, with results depending on the image; more is not always better |
| `meanline_func` | `sze_ml` | Fixes SKATE meanlines |
| `loss_function` | absolute error `abs(Y - y)` | Decides which traceline a segment is assigned to |
| `interpolate_func` | `spline_interpolate` | Fills gaps in a trace |
| `minute_mark_func` | `minute_mark_jump_func` | Detects and removes minute mark segments |
| `initial_array_func` | `array_transform` | Array conversion for the initial assignment (discards conflicting segments) |
| `array_func` | `array_transform(type = 'complex')` | Array conversion for each iteration (resolves conflicts per x-value) |
| `initial_segment_filter` | 40th percentile | Segment filter for the initial assignment |
| `segment_filter` | 25th percentile, halved each iteration | Segment filter for each iteration |
| `max_gap` | `100` | Largest x gap filled by the main interpolation method |
| `debug` | `None` | Image array. If given, meanline and traceline plots are saved |
| `output` | `'output'` | Folder for debug plots |

## Writing your own functions

**Loss function.** `loss_function(Y, y)` receives `Y`, the values of every traceline, and `y`, the segment's y-values. It returns an elementwise loss of the same shape as `Y`, which IS2TA averages per trace. The segment is assigned to the trace with the smallest average. Pass a single function to use it every iteration, or a list with one function per iteration.

```python
squared = lambda Y, y: (Y - y) ** 2
is2ta(segments, meanlines, iterations = 2, loss_function = squared)
is2ta(segments, meanlines, iterations = 2, loss_function = [squared, lambda Y, y: np.abs(Y - y)])
```

**Interpolation function.** `interpolate_func(row, max_gap)` takes the y-values of one trace as a 1D array with NaN in the gaps and returns the filled array. The default uses a cubic spline (not-a-knot) for gaps up to `max_gap` and a best fit line for larger gaps.

**Minute mark function.** `minute_mark_func(segment_data, segment_avgs)` returns `(minute_spacing, segment_data, tick_segment_len)`, where the returned `segment_data` has the minute mark segments removed.

**Array conversion functions.** `array_func(segment_data)` returns `(x_full, Y_main, Y_dups)`, where `Y_main` has one row per trace and one column per x-value, with NaN where no segment covers that x. The data frame passed in contains the columns `trace_id`, `final_trace_id`, `error` and `segment_length` alongside the segment `coordinates`. `Y_dups` is currently unused.

**Segment filters.** A filter is any function `f(segment_lengths, iteration)` that returns a minimum length:

```python
# keep only the longest 75% of segments at first, relaxing by 30% each iteration
is2ta(segments, meanlines, iterations = 4,
      segment_filter = quantile_segment_filter(0.25, 0.7))

# fixed length cutoff of 20 points
is2ta(segments, meanlines, segment_filter = lambda lengths, i: 20)
```