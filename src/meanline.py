import numpy as np

def get_metrics(X):
    slopes = (X[:, 1, 1] - X[:, 0, 1]) / (X[:, 1, 0] - X[:, 0, 0])
    intervals = 0.5 * np.abs(np.diff(X[:,0,1][::-1])) + 0.5 * np.abs(np.diff(X[:,1,1][::-1]))

    return slopes, intervals[::-1]

def fill_meanline_gaps(
    line_data,
    slope,
    interval_gap,
    max_interval_gap,
    min_interval_gap
):
    """
    Fill large gaps between meanlines and merge meanlines that are
    closer together than the minimum allowed interval.

    Input:
        line_data: NumPy array of shape (N, 5)
                   [slope, x0, y0, x1, y1]

        slope: Median meanline slope.

        interval_gap: Median interval between meanlines.

        max_interval_gap: Threshold for filling gaps.

        min_interval_gap: Minimum allowed interval between meanlines.
                          If two adjacent meanlines have a gap smaller
                          than this value, they are averaged into one line.

    Output:
        line_data_new: NumPy array of shape (M, 5)
    """

    line_data = line_data[
        np.argsort(line_data[:, -1])
    ]

    line_data_new = line_data.copy()

    for i in range(1, len(line_data)):

        gap = line_data[i, -1] - line_data[i-1, -1]

        if gap >= max_interval_gap:

            # Avoid division by zero
            if interval_gap <= 0:
                continue

            # Match original Sze algorithm
            num_add = round(gap / interval_gap)

            for n in range(1, num_add + 1):

                x0 = line_data[i-1, 1]
                y0 = line_data[i-1, 2] + n * interval_gap

                x1 = line_data[i-1, 3]
                y1 = line_data[i-1, 4] + n * interval_gap

                new_line = [
                    slope,
                    x0,
                    y0,
                    x1,
                    y1
                ]

                line_data_new = np.vstack([
                    line_data_new,
                    new_line
                ])

    # Sort after adding lines
    line_data_new = line_data_new[
        np.argsort(line_data_new[:, -1])
    ]

    merged_lines = []

    for line in line_data_new:

        # First line
        if len(merged_lines) == 0:
            merged_lines.append(line)
            continue

        previous_line = merged_lines[-1]

        gap = line[-1] - previous_line[-1]


        if gap < min_interval_gap:

            averaged_line = np.array([
                slope,
                (previous_line[1] + line[1]) / 2,
                (previous_line[2] + line[2]) / 2,
                (previous_line[3] + line[3]) / 2,
                (previous_line[4] + line[4]) / 2
            ])

            # Replace previous line with averaged line
            merged_lines[-1] = averaged_line


        else:
            merged_lines.append(line)

    line_data_new = np.array(merged_lines)


    line_data_new = line_data_new[
        np.argsort(line_data_new[:, -1])
    ]

    return line_data_new


def sze_ml(X):
    '''
    Original meanline algorithm as given by Sze.

    Input:
        X: NumPy array of shape (N, 2, 2)
           Each line is:
           [[x0, y0],
            [x1, y1]]

    Returns:
        line_data_new: NumPy array of shape (M, 5)
                       [slope, x0, y0, x1, y1]

        meanline_slope: median slope

        median_interval: median interval between meanlines
    '''
    try:
        slopes, intervals = get_metrics(X)

        # Make sure we actually have data
        if slopes.size == 0 or intervals.size == 0:
            raise ValueError(
                f"Empty slopes/intervals: "
                f"slopes={slopes.size}, intervals={intervals.size}"
            )

        m = np.median(slopes)
        min_interval = np.min(intervals)
        large_interval = np.quantile(intervals, 0.75)
        median_interval = np.median(intervals)

        # Filter outlier slopes based on quartiles
        slope_q1 = np.quantile(slopes, 0.25)
        slope_q3 = np.quantile(slopes, 0.75)

        mask = (
            (slopes >= slope_q1) &
            (slopes <= slope_q3)
        )

        line_data = np.column_stack([
            slopes[mask],
            X[mask, 0, 0],
            X[mask, 0, 1],
            X[mask, 1, 0],
            X[mask, 1, 1]
        ])

        line_data_new = fill_meanline_gaps(
            line_data,
            m,
            median_interval,
            large_interval,
            min_interval
        )

        return line_data_new, m, median_interval

    except Exception as e:
        print(f'Error in SZE meanline algorithm: {e}')

        # Fallback
        slopes, _ = get_metrics(X)

        return np.column_stack([
            slopes,
            X[:, 0, 0],
            X[:, 0, 1],
            X[:, 1, 0],
            X[:, 1, 1]
        ]), np.median(slopes) if slopes.size else np.nan, np.nan


def center_pivot(X, m):
    A = np.array([[1,-1],
                  [-1,1]])
    B = np.array([[1,1],
                  [1,1]])
    R_1 = np.array([[1,0],
                    [0,0]])
    R_2 = np.array([[0,1],
                    [0,0]])
    R_4 = np.array([[0,0],
                    [0,1]])
    
    return 0.5 * (m * A @ X @ R_2 + B @ X @ R_4) + X @ R_1


def pivot_ml(X):
    '''
    Pivot-based meanline algorithm.

    The algorithm calculates the median slope of the input meanlines and
    pivots the lines so that they are aligned according to this median
    slope. Meanlines associated with unusually large or small intervals
    are filtered using the interquartile range (IQR) criterion.

    After filtering, gaps between adjacent meanlines are calculated.
    When a gap is greater than twice the median meanline interval, new
    meanlines are inserted at the median interval spacing. These inserted
    meanlines use the median slope.

    Input:
        X: NumPy array of shape (N, 2, 2)
            Each line is represented by two endpoints:
            [[x0, y0],
            [x1, y1]]

    Returns:
        line_data: NumPy array of shape (M, 5)
                    Each row contains:
                    [slope, x0, y0, x1, y1]

                    M may be greater than or less than N depending on
                    filtering and gap filling.
    '''

    try:
        slopes, intervals = get_metrics(X)

        if slopes.size == 0 or intervals.size == 0:
            raise ValueError(
                f"Empty slopes/intervals: "
                f"slopes={slopes.size}, intervals={intervals.size}"
            )

        m = np.median(slopes)
        min_interval = np.min(intervals)
        large_interval = np.quantile(intervals, 0.75)
        median_interval = np.median(intervals)

        # Pivot the lines
        X_pivot = center_pivot(X, m)

        # Calculate intervals after pivoting
        _, intervals_pivot = get_metrics(X_pivot)

        q1, q3 = np.percentile(intervals, [25, 75])
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        indices = np.where(
            (intervals_pivot >= lower) &
            (intervals_pivot <= upper)
        )[0]

        keep_indices = np.union1d(indices, indices + 1)

        # Make sure indices don't exceed X
        keep_indices = keep_indices[
            keep_indices < X_pivot.shape[0]
        ]

        if keep_indices.size == 0:
            raise ValueError("No meanlines survived interval filtering")

        X_filtered = X_pivot[keep_indices, :, :]

        slopes_filtered, _ = get_metrics(X_filtered)

        line_data = np.column_stack([
            slopes_filtered,
            X_filtered[:, 0, 0],
            X_filtered[:, 0, 1],
            X_filtered[:, 1, 0],
            X_filtered[:, 1, 1]
        ])

        line_data = line_data[
            np.argsort(line_data[:, -1])
        ]

        line_data = fill_meanline_gaps(
            line_data,
            m,
            median_interval,
            large_interval,
            min_interval
        )

        return line_data, m, median_interval

    except Exception as e:
        print(f'Error in meanline algorithm: {e}')

        slopes, _ = get_metrics(X)

        return np.column_stack([
            slopes,
            X[:, 0, 0],
            X[:, 0, 1],
            X[:, 1, 0],
            X[:, 1, 1]
        ]), np.median(slopes) if slopes.size else np.nan, np.nan


def hough_ml(X):
    '''
    Hough-based meanline alignment algorithm. ***DEFUNCT - NOT IN USE**

    The algorithm calculates the slope of each input meanline and uses
    the median slope to establish a common orientation. Each meanline is
    then reconstructed using its adjusted intercept while sharing the
    median slope. This is mathematically equivalent to "aligning" all the points so they lie on a common line in Hough transform space.

    After alignment, gaps between adjacent meanlines are calculated.
    When a gap is greater than twice the median meanline interval, new
    meanlines are inserted at the median interval spacing. These inserted
    meanlines use the median slope.

    Input:
        X: NumPy array of shape (N, 2, 2)
            Each line is represented by two endpoints:
            [[x0, y0],
            [x1, y1]]

    Returns:
        line_data: NumPy array of shape (M, 5)
                    Each row contains:
                    [slope, x0, y0, x1, y1]

                    M may be greater than N if gaps are filled.
    '''

    try:
        slopes, intervals = get_metrics(X)

        if slopes.size == 0 or intervals.size == 0:
            raise ValueError(
                f"Empty slopes/intervals: "
                f"slopes={slopes.size}, intervals={intervals.size}"
            )

        if not np.all(np.isfinite(slopes)):
            raise ValueError("Slopes contain NaN or infinity")

        m = np.median(slopes)
        min_interval = np.min(intervals)
        large_interval = np.quantile(intervals, 0.75)
        median_interval = np.median(intervals)

        if not np.isfinite(m):
            raise ValueError(f"Median slope is invalid: {m}")

        if m == 0:
            raise ValueError("Median slope is zero; Hough alignment undefined")

        # Calculate intercepts
        intercepts = X[:, 0, 1] - slopes * X[:, 0, 0]

        denominator = m * np.sqrt(slopes**2 + 1)

        if np.any(denominator == 0):
            raise ValueError(
                "Zero denominator encountered during Hough alignment"
            )

        intercepts = intercepts * (
            (slopes * np.sqrt(m**2 + 1)) /
            denominator
        )

        if not np.all(np.isfinite(intercepts)):
            raise ValueError(
                "Hough intercept calculation produced NaN/infinity"
            )

        x0 = np.zeros(X.shape[0])
        y0 = intercepts
        x1 = X[:, 1, 0]
        y1 = m * x1 + intercepts

        line_data = np.column_stack([
            np.full(X.shape[0], m),
            x0,
            y0,
            x1,
            y1
        ])

        line_data = line_data[
            np.argsort(line_data[:, -1])
        ]

        line_data = fill_meanline_gaps(
            line_data,
            m,
            median_interval,
            large_interval,
            min_interval
        )

        return line_data, m, median_interval

    except Exception as e:
        print(f'Error in Hough: {e}')

        slopes, _ = get_metrics(X)

        return np.column_stack([
            slopes,
            X[:, 0, 0],
            X[:, 0, 1],
            X[:, 1, 0],
            X[:, 1, 1]
        ]), np.median(slopes) if slopes.size else np.nan, np.nan