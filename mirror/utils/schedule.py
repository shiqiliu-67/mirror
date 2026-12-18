"""Piecewise interpolation used for loss-weight and learning-rate schedules."""

import numpy as np


def interp_value(step, duration, start_value, end_value, method="linear"):
    """
    Interpolate a value between start_value and end_value at a given step.

    Args:
        step (float): current step (0-based)
        duration (float): total number of steps for interpolation
        start_value (float): initial value
        end_value (float): final value
        method (str): interpolation method: 'linear', 'cosine', 'sigmoid', 'exponential'

    Returns:
        float: interpolated value
    """
    if duration <= 0:
        return end_value

    t = np.clip(step / duration, 0.0, 1.0)
    delta = end_value - start_value

    if method == "linear":
        return start_value + t * delta

    elif method == "cosine":
        cos_t = (1 - np.cos(np.pi * t)) / 2
        return start_value + cos_t * delta

    elif method == "sigmoid":
        x = 12 * t - 6
        s = 1 / (1 + np.exp(-x))
        return start_value + s * delta

    elif method == "exponential":
        if start_value == 0 or end_value == 0:
            return start_value + t * delta
        return start_value * ((end_value / start_value) ** t)

    else:
        raise ValueError(f"Unknown interpolation method: {method}")


def general_interp(x, xp, fp, methods):
    """
    General piecewise interpolation with customizable methods per segment.

    Args:
        x (float): point to interpolate
        xp (list or array): x coordinates (must be sorted)
        fp (list or array): y values at each xp
        methods (list of str): interpolation methods for each segment

    Returns:
        float: interpolated value
    """
    xp = np.array(xp).flatten()
    fp = np.array(fp).flatten()

    if len(methods) != len(xp) - 1:
        raise ValueError("Length of 'methods' must be one less than length of 'xp'")

    for i in range(len(xp) - 1):
        if xp[i] <= x < xp[i+1]:
            return interp_value(x - xp[i], xp[i+1] - xp[i], fp[i], fp[i+1], method=methods[i])

    return fp[-1]  # Optionally extrapolate or raise an error here.
