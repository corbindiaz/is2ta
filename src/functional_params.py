import numpy as np
import pandas as pd
import warnings

from collections import defaultdict
from scipy.interpolate import CubicSpline

def array_transform(segment_data, type = 'simple'):
    '''Transform segment data into array format. Segments are grouped by their corresponding trace. Each row corresponds to a new trace, with columns corresponding to y-values. Going by trace, y-values from the segments data is inputed into the array. There are two accepted types of array_tranform:
        
        "simple": If one trace has two segments that have different y-values for the same x-value, both segments are discarded. Hence, segments are "globally discarded".
        
        "complex": Rather than discarding the entire segment, x-values are looked at one at a time. If one x-value has multiple y-values, than the y-value corresponding to the segment closest to the trace is kept. Using type="complex" requires needing an 'error' column in segment_data in order to compute which segment is closest to the trace.
    
    :segment_data: must include 'trace_id', and 'error' if type = "complex"
    :type: "simple" or "complex"
    
    :return: full range of x, matrix of Y values (trace by x-value), matrix with Y values discarded due to being duplicates (each column corresponds to a list of y-values discarded for that x-value)
    '''
    all_ids = np.sort(segment_data['trace_id'].unique())
    N = len(all_ids)
    grouped = segment_data.groupby('trace_id')
    
    # map to hold x_to_ys per trace_id and accumulate global x values
    id_to_xys = {}
    global_x_set = set()
    
    for trace_id, group in grouped:
        x_to_ys = defaultdict(list)
        for segment_id, coords in zip(group.index, group['coordinates']):
            for x, y in coords:
                x_to_ys[x].append((segment_id, y))
        id_to_xys[trace_id] = x_to_ys
        global_x_set.update(x_to_ys.keys())
    
    # global x range and map x to column index
    x_full = np.arange(min(global_x_set), max(global_x_set) + 1)
    X = len(x_full)
    x_to_col_idx = {x: i for i, x in enumerate(x_full)}
    
    # initialize
    Y_main = np.full((N, X), np.nan)
    duplicate_lists = [[] for _ in range(X)]
    
    if type == 'complex':
        error_lookup = segment_data['error'].to_dict()
    
    # process each trace_id
    for row_idx, trace_id in enumerate(all_ids):
        x_to_ys = id_to_xys[trace_id]

        if type == 'simple':
            # identify x with duplicate y values (by segment_id) globally
            segment_ids_to_remove = {
                seg_id
                for pairs in x_to_ys.values() if len(pairs) > 1
                for seg_id, _ in pairs
            }
            
            # process and separate clean vs. duplicate values
            for x, pairs in x_to_ys.items():
                col_idx = x_to_col_idx[x]
                clean = [(sid, y) for sid, y in pairs if sid not in segment_ids_to_remove]
        
                if len(clean) == 1:
                    Y_main[row_idx, col_idx] = clean[0][1]
                elif len(clean) > 1:
                    for seg_id, y in clean:
                        duplicate_lists[col_idx].append(y)

        if type == 'complex':
            # no global segment removal
            for x, pairs in x_to_ys.items():
                col_idx = x_to_col_idx[x]

                if len(pairs) == 1:
                    # only one segment with this x — keep it
                    Y_main[row_idx, col_idx] = pairs[0][1]
                else:
                    # multiple segments for the same x — choose one with smallest error
                    sorted_pairs = sorted(pairs, key=lambda tup: error_lookup.get(tup[0], np.inf))
                    best_segment = sorted_pairs[0]
                    Y_main[row_idx, col_idx] = best_segment[1]

                    # add the rest to duplicates
                    for seg_id, y in sorted_pairs[1:]:
                        duplicate_lists[col_idx].append(y)
  
    # convert duplicates to matrix
    M = max(len(ys) for ys in duplicate_lists)
    Y_dups = np.full((M, X), np.nan)
    for col_idx, ys in enumerate(duplicate_lists):
        Y_dups[:len(ys), col_idx] = ys

    return x_full, Y_main, Y_dups

def spline_interpolate(array, max_gap=200):
    '''Interpolates gaps in matrix of y-values. Small gaps use spline interpolation while larger gaps are interpolated by a best fit line.

    :array: Y_main from array_transform
    :max_gap: cuttoff to determine small vs. large gaps of NA values

    :return: interpolated Y_main
    '''
    array = array.copy()
    result = np.full_like(array, np.nan, dtype=float)
    skip_mask = np.zeros_like(array, dtype=bool)

    mask = np.isfinite(array)
    result[mask] = array[mask]

    gap_start = None
    for i in range(len(array)):
        if not mask[i] and gap_start is None:
            gap_start = i
        elif mask[i] and gap_start is not None:
            gap_end = i
            gap_len = gap_end - gap_start

            if gap_len > max_gap:
                skip_mask[gap_start:gap_end] = True

            gap_start = None

    valid_idx = np.where(np.isfinite(result) & ~skip_mask)[0]
    if len(valid_idx) > 1:
        spline = CubicSpline(valid_idx, result[valid_idx], extrapolate=False)
        interp_idx = np.where(~np.isfinite(result) & ~skip_mask)[0]
        result[interp_idx] = spline(interp_idx)

    final_mask = np.isfinite(result)
    if np.sum(final_mask) >= 2:
        x_fit = np.where(final_mask)[0]
        y_fit = result[x_fit]
        m, b = np.polyfit(x_fit, y_fit, 1)
        fill_idx = np.where(~np.isfinite(result))[0]
        result[fill_idx] = m * fill_idx + b

    return result

def tick_detect(df, diffs_col='diffs', flag_col='non_outlier'):
    '''Helper function in minute_mark_func. Detects minute tick marks when there is a noticable jump in the data.'''
    # initialize column with True
    df[flag_col] = True

    # conditions
    cond_current = df[diffs_col].between(-50, -25)
    cond_next = df[diffs_col].shift(-1).between(25, 50)

    # flag where both conditions are True
    to_flag = cond_current & cond_next

    # set the flag to False where the pattern is found
    df.loc[to_flag, flag_col] = False

    return df

def minute_mark_jump_func(segment_data, segment_avgs):
    '''Minute mark detection function. Detects outliers when there is a notable jump in the data. Jumps are then analyzed to find a common spacing: this determines the minute mark spacing, which is saved and used to further help detect minute marks.
    
    This function can be edited to be more accurate in filling in data for minute marks.
    '''
    segment_data = segment_data.copy()
    # extract first x from each list in 'coordinates'
    segment_data['x_first'] = segment_data['coordinates'].apply(lambda coords: coords[0][0])
    # extract avg y
    segment_data['y_avg'] = segment_avgs[:,1]
    
    segment_data = segment_data.sort_values(by=['final_trace_id', 'x_first'], ascending=[True, True]).reset_index(drop=True)
    
    # get differences
    differences = segment_data.groupby('final_trace_id')['y_avg'].diff()
    segment_data.loc[1:,'diffs'] = differences
    
    # identify possible minute marks
    segment_data['non_outlier'] = True
    segment_data = tick_detect(segment_data)
    segment_outliers = segment_data[~segment_data['non_outlier']]
    
    # get info from minute marks
    segment_outliers['spacing'] = segment_outliers.groupby('final_trace_id')['x_first'].diff()
    minute_spacing = segment_outliers.groupby('final_trace_id')['spacing'].median().median()
    tick_segment_len = np.quantile(segment_outliers['segment_length'], 0.75)
    
    # remove most minute marks
    segment_data_filtered = segment_data[segment_data['segment_length'] > tick_segment_len]

    return minute_spacing, segment_data_filtered, tick_segment_len
