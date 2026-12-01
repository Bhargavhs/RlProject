"""Exo frame index <-> BitCode display time, from fit_timing.py's timing['exo'].

If the fit has piecewise knots (knots_f, knots_d: one local line per camera sighting cluster, linearly interpolated
between clusters, extrapolated with the end clusters' rates), they are used; otherwise the global line s*f + o.
"""
import numpy as np


def exo_to_disp(ex, f):
    f = np.asarray(f, dtype=float)
    if 'knots_f' not in ex: return ex['s'] * f + ex['o']
    kf, kd = np.asarray(ex['knots_f'], float), np.asarray(ex['knots_d'], float)
    y = np.interp(f, kf, kd)
    lo, hi = (kd[1] - kd[0]) / (kf[1] - kf[0]), (kd[-1] - kd[-2]) / (kf[-1] - kf[-2])
    return np.where(f < kf[0], kd[0] + (f - kf[0]) * lo, np.where(f > kf[-1], kd[-1] + (f - kf[-1]) * hi, y))


def disp_to_exo(ex, d):
    d = np.asarray(d, dtype=float)
    if 'knots_f' not in ex: return (d - ex['o']) / ex['s']
    kf, kd = np.asarray(ex['knots_f'], float), np.asarray(ex['knots_d'], float)
    y = np.interp(d, kd, kf)
    lo, hi = (kf[1] - kf[0]) / (kd[1] - kd[0]), (kf[-1] - kf[-2]) / (kd[-1] - kd[-2])
    return np.where(d < kd[0], kf[0] + (d - kd[0]) * lo, np.where(d > kd[-1], kf[-1] + (d - kd[-1]) * hi, y))


def local_fps(ex, f0, f1):
    """Mean exo frame rate over frames [f0, f1)."""
    return (f1 - f0) / float(exo_to_disp(ex, f1) - exo_to_disp(ex, f0))
