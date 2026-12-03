"""Fixed-length rolling windows, each evaluated independently.

``windows(x, w)`` is a zero-copy ``(n, w)`` view whose row ``i`` holds ``x[i-w+1 .. i]`` (rows
before the first full window are padded with NaN, so their results are NaN). Every rolling
statistic here reduces one row at a time, instead of updating a running sum as bars arrive.

That costs a little speed and buys exactness: a window's result depends only on the values inside
it, never on how much history came before. So the same function gives **bit-identical** results on
the full history, on history truncated at any date, and on the short buffer a live engine keeps.
The look-ahead tests rely on this to compare with ``==`` instead of a tolerance.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def windows(x: np.ndarray, w: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    padded = np.concatenate([np.full(w - 1, np.nan), x])
    return sliding_window_view(padded, w)


def lag(x: np.ndarray, k: int) -> np.ndarray:
    """``x`` shifted ``k`` bars later (the first ``k`` values become NaN)."""
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    if k < len(x):
        out[k:] = x[:len(x) - k]
    return out


def rolling_sum(x: np.ndarray, w: int) -> np.ndarray:
    return windows(x, w).sum(axis=1)


def rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    return windows(x, w).mean(axis=1)


def rolling_std(x: np.ndarray, w: int, ddof: int = 1) -> np.ndarray:
    return windows(x, w).std(axis=1, ddof=ddof)


def rolling_max(x: np.ndarray, w: int) -> np.ndarray:
    return windows(x, w).max(axis=1)


def log_path(log_returns: np.ndarray, closes: int) -> np.ndarray:
    """``(n, closes)`` cumulative log price over the last ``closes`` closes, starting at 0.

    Built from the ``closes - 1`` returns inside the window only, so it is a price path relative to
    the window's first close: ratios within it are exact, and no history outside the window is used.
    """
    w = windows(log_returns, closes - 1)
    return np.concatenate([np.zeros((w.shape[0], 1)), np.cumsum(w, axis=1)], axis=1)
