"""
fan_baseline.py - the simplest method that sees the same input as the network.

Two limits on the accelerometer window, no training of weights:
  vibration 5-100 Hz above the first limit    -> unbalanced
  otherwise 400-500 Hz above the second limit -> outlet blocked
  otherwise                                   -> normal
The limits are fitted on the training recordings of the network. A network that is
not better than this is not worth putting on the board.
"""
from __future__ import annotations

import numpy as np

import train_fan_model as tm

FS = 1667.0                      # measured sample rate, stable within 0.1 %
BANDS = {"unbalanced_mg": (5, 100), "blocked_mg": (400, 500)}


def band_levels(x) -> dict:
    """Vibration in each band in mg, one value per window. x as it goes into the network."""
    n = x.shape[1]
    w = np.hanning(n)[:, None]
    amp = np.sqrt(((2 * np.abs(np.fft.rfft(x * tm.SCALE_MG * w, axis=1)) / w.sum()) ** 2).sum(2))
    f = np.fft.rfftfreq(n, 1 / FS)
    return {k: np.sqrt((amp[:, (f >= lo) & (f < hi)] ** 2).sum(1)) for k, (lo, hi) in BANDS.items()}


def best_limit(low, high) -> float:
    """Limit with the fewest errors between two groups, in the middle of its gap."""
    v = np.unique(np.concatenate([low, high]))
    mid = np.sqrt(v[:-1] * v[1:])
    low, high = np.sort(low), np.sort(high)
    errors = (len(low) - np.searchsorted(low, mid, "right")) + np.searchsorted(high, mid, "right")
    good = mid[errors == errors.min()]
    return float(good[len(good) // 2])


def fit(recs) -> dict:
    x, y, _ = tm.windows(recs, 512)
    v, c = band_levels(x), [k[4:] for k in tm.CLASSES]
    is_ = lambda s: y == c.index(s)
    return {"unbalanced_mg": round(best_limit(v["unbalanced_mg"][~is_("unbalanced")], v["unbalanced_mg"][is_("unbalanced")]), 2),
            "blocked_mg": round(best_limit(v["blocked_mg"][is_("normal")], v["blocked_mg"][is_("outlet_blocked")]), 2)}


def predict(x, limits: dict):
    """One-hot, so that it can be scored like the network."""
    v, c = band_levels(x), [k[4:] for k in tm.CLASSES]
    state = np.where(v["unbalanced_mg"] > limits["unbalanced_mg"], c.index("unbalanced"),
                     np.where(v["blocked_mg"] > limits["blocked_mg"], c.index("outlet_blocked"), c.index("normal")))
    return np.eye(len(c))[state]
