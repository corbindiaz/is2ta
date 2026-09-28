# imports
import os
import warnings
from functools import partial

import numpy as np
import pandas as pd



import matplotlib.pyplot as plt
import matplotlib.cm as cm

from .utils import (skate_processing, meanline_processing, get_segment_avgs, cluster_traces)
from .meanline import (sze_ml)
from .functional_params import (array_transform, spline_interpolate, minute_mark_jump_func)
from .cleaning import (spike_remover)

def get_tracelines(segment_data, meanline_array_fixed, median_interval, segment_avgs):
    """
    Create tracelines from the fixed meanlines.

    Tracelines are meanlines that have been adjusted to more closely fit the data for the
    purposes of segment assignment. Each new line is a line of best fit to the closest 100
    points to the meanline, taken at evenly spaced x-coordinates. Lines that are too close
    to each other are then deleted. Since the lines are refit to the data, they are no longer
    accurate meanlines, hence the name traceline.

    Parameters
    ----------
    segment_data : pd.DataFrame
        Output of ``skate_processing(segments.json)``.
    meanline_array_fixed : np.ndarray
        Array output of Sze's meanline algorithm.
    median_interval : float
        Median gap between meanlines.
    segment_avgs : np.ndarray
        Array of the centroids of each segment.

    Returns
    -------
    tracelines : np.ndarray
        Traceline data sorted by y-position, where each row is ``[slope, x0, y0, xn, yn]``.
    """
    # x start and stop of centroids
    start = np.min(segment_avgs[:,0])
    stop = np.max(segment_avgs[:,0])

    # shift newly created lines by refitting the line to the closest 100 points to the line, with even x coordinates
    n_sample = 100
    bins_len = (stop-start)/100
    line_fitted_data = np.zeros((len(meanline_array_fixed), 2))
    for i, line in enumerate(meanline_array_fixed):
        x = np.zeros(100)
        y = np.zeros(100)
        for n in range(100):
            filter = (segment_avgs[:,0] >= n*(bins_len) + start) & (segment_avgs[:,0] <= (n+1)*(bins_len) + start)
            segment_avgs_filter = segment_avgs[filter]
            distances = np.abs((line[0]*(0 - line[1]) + line[2] + line[0]*segment_avgs_filter[:,0] - segment_avgs_filter[:,1]) / np.sqrt(1 + line[0]**2))
            closest_point_arg = np.argmin(distances)
            x[n] = segment_avgs_filter[closest_point_arg, 0]
            y[n] = segment_avgs_filter[closest_point_arg, 1]
        m, k = np.polyfit(x, y, 1)
        line_fitted_data[i] = [m,k]

    line_data_fitted = np.column_stack([
        line_fitted_data[:, 0],
        meanline_array_fixed[:, 1],
        line_fitted_data[:, 1],
        meanline_array_fixed[:, 3],
        meanline_array_fixed[:, 3] * line_fitted_data[:, 0] + line_fitted_data[:, 1]
    ])

    # delete lines that are too close, keeping the one that gives better spacing
    delete_filter = np.ones(len(line_data_fitted), dtype=bool)
    for i in range(1, len(line_data_fitted)):
        if not delete_filter[i-1]:
            previous = i-2
            current = i 
        else:
            previous = i-1
            current = i
        interval = line_data_fitted[current, -1] - line_data_fitted[previous, -1]
        if interval <= median_interval/2: # diff threshold?
            # []_spacing gives the resulting spacing difference assuming that ~[] is removed (current/previous)
            try:
                next_y = line_data_fitted[current+1, -1]
            except:
                next_y = line_data_fitted[current, -1] + median_interval
            current_spacing = np.abs((next_y - line_data_fitted[current-1, -1]) - (line_data_fitted[current, -1] - line_data_fitted[previous-1, -1]))
            previous_spacing = np.abs((next_y - line_data_fitted[previous, -1]) - (line_data_fitted[previous, -1] - line_data_fitted[previous-1, -1]))
            if current_spacing <= previous_spacing:
                delete_filter[previous] = False
            else:
                delete_filter[current] = False

    line_data_final = line_data_fitted[delete_filter]
    line_data_w_slopes = line_data_final[np.argsort(line_data_final[:, -1])]

    return line_data_w_slopes

def quantile_segment_filter(q0 = 0.25, decay = 0.5):
    """
    Build a segment filter based on a quantile of the segment lengths.

    A segment filter is any function ``f(segment_lengths, iteration)`` that returns a minimum
    length. Segments must be strictly longer than this length to be kept. The filter built here
    uses the quantile ``q0 * decay**iteration``, so fewer segments are removed as iterations progress.

    Parameters
    ----------
    q0 : float, default: 0.25
        Quantile used at iteration 0.
    decay : float, default: 0.5
        Factor the quantile is multiplied by after each iteration. A value of 1 keeps it constant.

    Returns
    -------
    min_length : callable
        Segment filter with signature ``min_length(segment_lengths, iteration) -> float``.
    """
    def min_length(segment_lengths, iteration):
        return np.quantile(segment_lengths, q0 * decay**iteration)
    return min_length

# full algorithm
def is2ta(segments, 
          meanlines,
          iterations = 1,
          interpolate = True,
          meanline_func = sze_ml, 
          loss_function = lambda x,y: np.abs(x-y), 
          interpolate_func = spline_interpolate,
          minute_mark_func = minute_mark_jump_func, 
          initial_array_func = array_transform,
          array_func = partial(array_transform, type = 'complex'),
          initial_segment_filter = quantile_segment_filter(0.4, 1.0),
          segment_filter = quantile_segment_filter(0.25, 0.5),
          max_gap = 100,
          debug = None, 
          output = 'output'):
    
    """
    Run the full IS2TA (Iterative Segment-to-Trace Assignment) algorithm.

    Parameters
    ----------
    segments : dict | list
        SKATE segment data (segments.json).
    meanlines : dict | list
        SKATE meanline data.
    iterations : int, default: 1
        Number of assignment passes after the initial assignment. With ``m`` iterations the final
        traces are ``F(m+1)``. Must be at least 1.
    meanline_func : callable, default: sze_ml
        Fixes the SKATE meanlines. Signature ``f(meanline_array) -> (meanline_array, median_slope, median_interval)``.
    loss_function : callable | list[callable], default: absolute error
        Elementwise loss ``l(Y, y)``, where ``Y`` holds the traceline values at the segment's
        x-values (shape: traces x points) and ``y`` holds the segment's y-values. The segment is
        assigned to the trace with the lowest mean loss. A list gives one loss function per
        iteration, and must have length ``iterations``.
    interpolate_func : callable, default: spline_interpolate
        Fills the NaN gaps of a single trace. Signature ``f(row, max_gap) -> row``.
    minute_mark_func : callable, default: minute_mark_jump_func
        Detects and removes minute mark segments. Signature
        ``f(segment_data, segment_avgs) -> (minute_spacing, segment_data, tick_segment_len)``.
    initial_array_func : callable, default: array_transform
        Array conversion used in the initial assignment. Signature
        ``f(segment_data) -> (x_full, Y_main, Y_dups)``.
    array_func : callable, default: array_transform with type='complex'
        Array conversion used in each iteration. Same signature as ``initial_array_func``.
    initial_segment_filter : callable, default: quantile_segment_filter(0.4, 1.0)
        Segment filter for the initial assignment. Signature
        ``f(segment_lengths, iteration) -> minimum_length``.
    segment_filter : callable, default: quantile_segment_filter(0.25, 0.5)
        Segment filter for each iteration. Same signature as ``initial_segment_filter``.
    max_gap : int, default: 100
        Largest x gap that ``interpolate_func`` fills with its main method.
    debug : np.ndarray | None, default: None
        Image array. If given, the meanline and traceline plots are saved to ``output``.
    output : str, default: "output"
        Folder in which the debug plots are saved.

    Returns
    -------
    x_full : np.ndarray
        x-values shared by every trace.
    Y_final : np.ndarray
        y-values of each trace, gaps interpolated
    Y_obs: npdarray
        y-values of each trace, no interpolation
    Y_dups : np.ndarray
        Discarded y-values that were not matched to any particular trace
    minute_spacing : float
        Detected spacing between minute marks.
    """
    # phase 1: meanline and traceline creation
    # skate segment and meanline data is processed and cleaned. tracelines are computed from the cleaned meanlines.

    if iterations < 1:
        raise ValueError("iterations must be at least 1")

    # a single loss function is reused every iteration, a list gives one loss function per iteration
    if isinstance(loss_function, (list, tuple, np.ndarray)):
        if len(loss_function) != iterations:
            raise ValueError(
                f"Loss Function Array length is {len(loss_function)}, "
                f"but expected {iterations}."
            )
    else:
        loss_function = np.full(iterations, loss_function, dtype=object)

    segment_data = skate_processing(segments)
    meanline_array = meanline_processing(meanlines)


    if debug is not None:
        os.makedirs(output, exist_ok=True)
        plt.figure(figsize=(12, 10))
        height, width = debug.shape
        # flip y so the image and plots share the same orientation
        plt.imshow(debug, cmap='gray', extent=[0, width, 0, height])

        # overlay meanlines
        plt.plot(
            meanline_array[:, :, 0].T,
            -meanline_array[:, :, 1].T + height,
            color='cyan',
            linewidth=1
        )

        plt.title('Meanlines')
        plt.tight_layout()
        file_name = 'meanlines.png'
        full_path = os.path.join(output, file_name)
        plt.savefig(full_path, bbox_inches='tight')
        plt.close()

    segment_avgs = get_segment_avgs(segment_data)

    # fix the meanlines (slopes, spacing, missing lines), then refit them to the data to get the initial tracelines F(0)
    meanline_array, median_slope, median_interval  = meanline_func(meanline_array)
    tracelines = get_tracelines(segment_data, meanline_array, median_interval, segment_avgs)
    labels = cluster_traces(tracelines, median_interval / 4)

    if debug is not None:
        plt.figure(figsize=(12, 10))

        # flip y so the image and plots share the same orientation
        plt.imshow(debug, cmap='gray', extent=[0, width, 0, height])

        n_classes = len(np.unique(labels))
        cmap = plt.get_cmap('tab20', n_classes)

        # overlay tracelines, colored by cluster
        for idx, row in enumerate(tracelines):
            line = np.array(row[1:]).reshape(2,2)
            plt.plot(line[:, 0], -line[:, 1]+height, color=cmap(int(labels[idx])), linewidth=1)

        plt.title('Tracelines 1')
        plt.tight_layout()
        file_name = 'tracelines_first.png'
        full_path = os.path.join(output, file_name)
        plt.savefig(full_path, bbox_inches='tight')
        plt.close()

    # phase 2: initial traceline assignment and interpolation
    # initial assignment F(0) -> F(1). this step is always done once, regardless of iterations.
    # each segment goes to its closest traceline, short segments are dropped, and conflicting x-values
    # are resolved crudely (no loss function). gaps are then interpolated to give the first trace estimate F(1).

    new_ids = []
    for coord in segment_avgs:
        # assigns each segment to a traceline based on which traceline the segment centroid is closest to
        distances = np.abs((tracelines[:,0]*(0 - tracelines[:, 1]) + tracelines[:, 2] + tracelines[:, 0]*coord[0] - coord[1]) / np.sqrt(1 + tracelines[:, 0]**2))
        line_num = np.argmin(distances)
        new_ids.append(line_num)

    segment_data['trace_id'] = new_ids

    # remove segments that are too small (segmentation errors, smudges, tick marks, low data availability, etc.)
    segment_data['segment_length'] = segment_data['coordinates'].apply(len)
    outlier_len = initial_segment_filter(segment_data['segment_length'], 0)
    segment_data_first_filtered = segment_data[segment_data['segment_length'] > outlier_len]

    # array conversion and interpolation
    x_full, Y_main_first, Y_dups_first = initial_array_func(segment_data_first_filtered) # Y_dups_first not needed
    Y_interpolate_first = np.apply_along_axis(lambda x: interpolate_func(x, max_gap = max_gap),
                                              axis = 1,
                                              arr = Y_main_first)
    
    # phase 3: iterative traceline assignment and interpolation
    # each iteration treats the interpolated traces as the new tracelines and repeats the assignment.
    # segments are assigned with the loss function, minute marks are removed, and short segments are filtered
    # (the filter is normally relaxed each iteration so more segments are used as the tracelines improve).
    # the array conversion keeps the best y-value for each x instead of discarding conflicting segments.
    # interpolation is always run here so the next iteration has a better traceline, even if interpolate = False.
    # after the last iteration, the interpolated traces are returned if interpolate = True, otherwise only observed data.
    #
    # possible improvements: a minute mark function that uses minute mark data instead of interpolated gaps,
    # and a loss that accounts for smoothness (L1 on the fourier transform, or L2 regularization).

    segment_data['final_trace_id'] = -1 # -1 used as placeholder for unknown trace
    segment_data['error'] = np.inf


    Y_interpolate_placeholder = Y_interpolate_first
    for iter in range(iterations):
        for idx, segment_row in segment_data.iterrows():
            x = np.array(segment_row['coordinates'])[:, 0]
            y = np.array(segment_row['coordinates'])[:,1]
            x_indices = np.where(np.isin(x_full, x))[0]
            if not x_indices.size > 0:
                continue
            else:
                Y = Y_interpolate_placeholder[:,x_indices]
                try:
                    errors = np.mean(loss_function[iter](Y, y), axis = 1)
                    new_trace = np.argmin(errors)
                    segment_data.loc[idx, 'final_trace_id'] = new_trace
                    segment_data.loc[idx, 'error'] = errors[new_trace] 
                except:
                    continue
        
        segment_data_valid_traces = segment_data[segment_data.final_trace_id != -1]
        segment_avgs_valid = segment_avgs[segment_data.final_trace_id != -1]
        minute_spacing, segment_data_filtered, tick_segment_len = minute_mark_func(segment_data_valid_traces, segment_avgs_valid)

        # remove small segments
        outlier_segment_len = segment_filter(segment_data_filtered['segment_length'], iter)
        segment_data_filtered_known = segment_data_filtered[segment_data_filtered['segment_length'] > outlier_segment_len]
        segment_data_filtered_unknown = segment_data_filtered[segment_data_filtered['segment_length'] <= outlier_segment_len] # not currently used
        
        x_full, Y_obs, Y_dups = array_func(segment_data_filtered_known) # Y_dups currently not used
        Y_interpolate = np.apply_along_axis(lambda x: interpolate_func(x, max_gap = max_gap), axis = 1, arr = Y_obs)

        Y_interpolate_placeholder = Y_interpolate

    Y_trans = Y_interpolate
    #Y_trans, x = clip(Y_main, Y_interpolate, x_full)
    

    # fix y-values based on meanlines
    #theta = np.arctan(median_slope)
    #Y_trans = np.apply_along_axis(lambda y: y_transform(x, y, theta), axis = 1, arr = Y_trans)

    Y_second_raw = np.apply_along_axis(lambda x: np.diff(np.diff(x)), axis=1, arr=Y_trans)
    # pad with NaNs at beginning and end
    Y_second = np.full_like(Y_trans, np.nan)
    Y_second[:, 1:-1] = Y_second_raw

    Y_to_remove = np.apply_along_axis(spike_remover, axis = 1, arr = Y_second)
    Y_cleaned = Y_trans.copy()
    Y_cleaned[np.isnan(Y_to_remove)] = np.nan
    Y_cleaned = np.apply_along_axis(lambda x: spline_interpolate(x, max_gap = 200), axis = 1, arr = Y_cleaned)

    Y_final = Y_cleaned

    return x_full, Y_final, Y_obs, Y_dups, minute_spacing