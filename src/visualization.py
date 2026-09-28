import numpy as np

import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.image as mpimg
from matplotlib.ticker import FuncFormatter

from PIL import Image, ImageEnhance, ImageOps
from skimage.color import rgb2gray
from skimage import exposure

from .meanline import (get_metrics)


def image_load(file_path):
    img = mpimg.imread(file_path)
    # Convert to grayscale if it's RGB
    if img.ndim == 3:
        img = rgb2gray(img)

    # Enhance contrast
    img = exposure.rescale_intensity(img, in_range='image', out_range=(0, 1))
    # Downcast to float16 to save memory (or uint8 if 0–255 range is okay)
    img = img.astype(np.float16)

    return img

def image_overlay(x, Y, Y_, samples_per_min, img,
                  limits = None,
                  display = True,
                  save = False):
    fig, ax = plt.subplots(figsize=(12, 8))

    height, width = img.shape
    ax.imshow(img, cmap='gray', extent=[0, width, 0, height])

    Y_plotting = -Y + height
    Y_orignal_plotting = -Y_ + height
    mask = np.isin(Y_plotting, Y_orignal_plotting)
    Y_obs = Y_orignal_plotting.copy()
    Y_obs[~mask] = np.nan

    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:cyan', 'tab:pink']
    for id in range(Y.shape[0]):
        index = id % len(colors)
        ax.plot(x, Y_plotting[id], color=colors[index], linewidth = 0.1, linestyle = 'dotted')
        ax.plot(x, Y_obs[id], color=colors[index], linewidth = 0.1)
    if limits is not None:
        x1, x2, y1, y2 = limits
        ax.set_xlim(x1, x2)
        ax.set_ylim(y1, y2)
    
    interp_handle = mlines.Line2D([], [], color='black', linestyle='dotted', label='Interpolated')
    obs_handle = mlines.Line2D([], [], color='black', linestyle='solid', label='Observed')
    ax.legend(handles=[interp_handle, obs_handle])
    plt.tight_layout()

    if display:
        plt.show()
    if save != False:
        plt.savefig(save+".svg", format='svg', dpi=1200, bbox_inches="tight")

    plt.close()

##### Visualization of meanlines

def outlier_masks(y):
    q1 = np.percentile(y, 25)
    q3 = np.percentile(y, 75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = (y < lower) | (y > upper)
    inliers = ~outliers

    return outliers, inliers

def add_background_image(ax, lines, image_path, alpha=0.25, downsample=4):
    if image_path is None:
        return

    img = Image.open(image_path).convert("L")
    img = ImageEnhance.Contrast(img).enhance(2)
    img = ImageOps.invert(img)

    # Downsample to speed rendering
    w, h = img.size
    img = img.resize((w // downsample, h // downsample), Image.Resampling.BILINEAR)

    img = np.asarray(img)

    ax.imshow(
        img,
        cmap = 'gray',
        extent=[0, w, 0, h],
        aspect="auto",
        alpha=alpha,
        interpolation="bilinear",
        zorder=0,
    )

    return h

def make_meanline_metric_plot(
    lines,
    lines_after,
    image_path=None,
):
    N = len(lines)
    N_prime = len(lines_after)
    slopes, intervals = get_metrics(lines)
    slopes_after, intervals_after = get_metrics(lines_after)

    slope_outliers, _ = outlier_masks(slopes)
    interval_outliers, _ = outlier_masks(intervals)

    fig = plt.figure(figsize=(25, 15))
    gs = fig.add_gridspec(
        3, 2,
        height_ratios=[5, 1, 1],
        hspace=0.25,
        wspace=0.1,
    )

    ax_lines = fig.add_subplot(gs[0, 0])
    ax_overlay = fig.add_subplot(gs[0, 1])

    ax_slope = fig.add_subplot(gs[1, 0])
    ax_interval = fig.add_subplot(gs[1, 1])

    ax_slope_after = fig.add_subplot(gs[2, 0], sharex=ax_slope)
    ax_interval_after = fig.add_subplot(gs[2, 1], sharex=ax_interval)

    h = add_background_image(ax_lines, lines, image_path, 1)
    h = add_background_image(ax_overlay, lines, image_path, 1)

    # =====================================================
    # Top-left: original lines with outliers
    # =====================================================

    for i, line in enumerate(lines):
        line = np.asarray(line)

        color = "red" if slope_outliers[i] else "blue"

        ax_lines.plot(
            line[:, 0],
            -line[:, 1] + h,
            color=color,
            linewidth=2.5,
            zorder=5
        )

    ys = np.array([line[0][1] for line in lines])

    for i, is_outlier in enumerate(interval_outliers):

        if not is_outlier:
            continue

        idx1 = i
        idx2 = i+1

        y_mid = -(ys[idx1] + ys[idx2]) / 2  + h

        xmin = min(lines[idx1][0][0], lines[idx1][1][0])
        xmax = max(lines[idx1][0][0], lines[idx1][1][0])

        ax_lines.hlines(
            y_mid,
            xmin,
            xmax,
            color="red",
            linewidth=2.5,
            linestyle="--",
            zorder=6
        )

    ax_lines.set_title("Original (n = " + str(N) + ")")
    #ax_lines.set_aspect("equal")
    ax_lines.set_xticks([])
    ax_lines.set_yticks([])

    # =====================================================
    # Top-right: old + new
    # =====================================================

    for line in lines_after:
        line = np.asarray(line)
        ax_overlay.plot(
            line[:, 0],
            -line[:, 1] + h,
            color="blue",
            linewidth=2.5,
            zorder=6
        )

    ax_overlay.set_title("Original + Updated (n = " + str(N_prime) + ")")
    #ax_overlay.set_aspect("equal")
    ax_overlay.set_xticks([])
    ax_overlay.set_yticks([])

    # =====================================================
    # Middle-left: slope boxplot
    # =====================================================

    ax_slope.boxplot(
        slopes,
        orientation="horizontal",
        showfliers=False,
    )

    y = np.random.normal(1, 0.08, len(slopes))

    ax_slope.plot(
        slopes[~slope_outliers],
        y[~slope_outliers],
        "o",
        color="black",
        ms=5,
    )

    ax_slope.plot(
        slopes[slope_outliers],
        y[slope_outliers],
        "o",
        color="red",
        ms=5,
    )

    ax_slope.set_xlabel("Slope")
    ax_slope.set_yticks([])

    # =====================================================
    # Middle-right: interval boxplot
    # =====================================================

    ax_interval.boxplot(
        intervals,
        orientation="horizontal",
        showfliers=False,
    )

    y = np.random.normal(1, 0.08, len(intervals))

    ax_interval.plot(
        intervals[~interval_outliers],
        y[~interval_outliers],
        "o",
        color="black",
        ms=5,
    )

    ax_interval.plot(
        intervals[interval_outliers],
        y[interval_outliers],
        "o",
        color="red",
        ms=5,
    )

    ax_interval.set_xlabel("Interval")
    ax_interval.set_yticks([])

    # =====================================================
    # Bottom-left: updated slopes (same x-axis)
    # =====================================================

    y = np.random.normal(1, 0.08, len(slopes_after))

    ax_slope_after.plot(
        slopes_after,
        y,
        "o",
        color="black",
        ms=5,
    )

    ax_slope_after.set_xlabel("Updated Slope")
    ax_slope_after.set_yticks([])

    # =====================================================
    # Bottom-right: updated intervals (same x-axis)
    # =====================================================

    y = np.random.normal(1, 0.08, len(intervals_after))

    ax_interval_after.plot(
        intervals_after,
        y,
        "o",
        color="black",
        ms=5,
    )

    ax_interval_after.set_xlabel("Updated Interval")
    ax_interval_after.set_yticks([])

    # Clean up
    for ax in [
        ax_slope,
        ax_interval,
        ax_slope_after,
        ax_interval_after,
    ]:
        ax.spines["left"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)

    plt.tight_layout()
    #plt.show()