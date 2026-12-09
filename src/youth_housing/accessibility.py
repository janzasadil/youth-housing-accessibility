import numpy as np


def cdf_left_bounds(x, p, q, eps=0.0):
    """Conservative envelopes on F(x-); equality preserves possible atoms."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    if (p.ndim != 1 or q.shape != p.shape or not len(p)
            or not np.isfinite(x) or not np.isfinite(eps) or eps < 0
            or not np.isfinite(p).all() or not np.isfinite(q).all()
            or not np.all((0 < p) & (p < 1)) or not np.all(q > 0)
            or not np.all(np.diff(p) > 0) or not np.all(np.diff(q) >= 0)):
        raise ValueError("Invalid quantile specification")
    return (float(np.max(np.r_[0., p[q + eps < x]])),
            float(np.min(np.r_[1., p[q - eps >= x]])))


def access_bounds(x, p, q, eps=0.0):
    lo, hi = cdf_left_bounds(x, p, q, eps)
    return 1 - hi, 1 - lo


def access_interp(x, p, q, method="linear"):
    cdf_left_bounds(x, p, q)
    p, q = np.asarray(p), np.asarray(q)
    if x < q[0] or x > q[-1] or np.any(np.diff(q) <= 0):
        return float("nan")
    if method == "linear":
        return float(1 - np.interp(x, q, p))
    if method == "log":
        return float(1 - np.interp(np.log(x), np.log(q), p))
    raise ValueError("Unknown interpolation method")


def sharing_gain_bounds(x_alone, x_shared, p, q, eps=0.0):
    cdf_left_bounds(x_alone, p, q, eps)
    cdf_left_bounds(x_shared, p, q, eps)
    if x_alone == x_shared:
        return 0., 0.
    if x_shared > x_alone:
        lo, hi = sharing_gain_bounds(x_shared, x_alone, p, q, eps)
        return -hi, -lo
    la, ua = cdf_left_bounds(x_alone, p, q, eps)
    ls, us = cdf_left_bounds(x_shared, p, q, eps)
    return max(0., la - us), min(1., ua - ls)
