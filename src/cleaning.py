import numpy as np
import pandas as pd


def clip(Y_main, Y_interpolate, x_full, gap_run=50, onset_run=10):
    '''Clips beginning of array. The beginning of the array usually starts at segmentation errors on the left of the image. These are removed by finding large gaps in between these segments and where the rest of the data starts by searching for large gaps of interpolated segments. Then, the matrix is aligned so they all begin at a common x-value.
    
    :gap_run: the length of interpolated gaps used to detect that the trace started at an incorrect segment.
    :onset_run: the length of non-interpolate gap proceeding the interpolate gap to determine when the actual data starts.
    
    :returns: cleaned y-value matrix, new x range
    '''
    n_rows, n_cols = Y_main.shape
    finite_mask = np.isfinite(Y_main)

    nan_mask = ~finite_mask
    gap_window = np.ones(gap_run, dtype=int)
    gap_counts = np.apply_along_axis(
        lambda row: np.convolve(row, gap_window, mode='same'),
        axis=1, arr=nan_mask.astype(int)
    )
    gap_starts = np.argmax(gap_counts >= gap_run, axis=1)
    no_gap = ~np.any(gap_counts >= gap_run, axis=1)
    gap_starts[no_gap] = 0

    start_indices = np.full(n_rows, np.nan, dtype=float)
    onset_window = np.ones(onset_run, dtype=int)

    for r in range(n_rows):
        search_start = gap_starts[r] + gap_run
        if search_start >= n_cols:
            continue
        onset_counts = np.convolve(finite_mask[r], onset_window, mode='same')
        onset_counts[:search_start] = 0
        if np.any(onset_counts >= onset_run):
            start_indices[r] = np.argmax(onset_counts >= onset_run)

    median_start = np.nanmedian(start_indices)
    start = int(np.round(median_start))

    Y_masked = Y_interpolate[:, start:]
    x = np.arange(Y_masked.shape[1]) + x_full[start]

    last_row = Y_masked[-1].copy()
    last_nan_mask = ~np.isfinite(last_row).astype(int)
    # convolve to detect "long" gaps of NaNs
    gap_counts_end = np.convolve(last_nan_mask, gap_window, mode='same')
    # find the last position where gap >= gap_run
    large_gap_indices = np.where(gap_counts_end >= gap_run)[0]
    if len(large_gap_indices) > 0:
        cutoff = large_gap_indices[-1] + 1  # everything after this becomes NaN
        Y_masked[-1, cutoff:] = np.nan
    else:
        # if no large gap, optionally NaN all the trailing part after last non-NaN
        last_valid = np.max(np.where(np.isfinite(last_row))[0]) + 1
        Y_masked[-1, last_valid:] = np.nan

    return Y_masked, x

def spike_remover(array, limit = 15):
    '''Remove spikes based on outlier second derivative values.'''
    array = array.copy()
    for i in range(1, len(array)-26):
        if np.abs(array[i]) > limit:
            sign = np.sign(array[i])
            for j in range(i+1, i+25):
                if -sign*array[j] > limit:
                    array[i:j] = None
                    break
    return array

def y_transform(x, y, angle):
    '''Adjust y-axis based on meanlines.'''
    return y - np.arctan(angle)*x