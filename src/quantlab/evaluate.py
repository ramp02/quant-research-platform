"""How predictive each feature is: the information coefficient.

The IC on a date is the Spearman rank correlation, across the universe, between a feature and the
label. Its average over dates says whether ranking stocks by the feature would have ranked their
later returns. Because labels over ``h`` days overlap, consecutive daily ICs are correlated, so the
t-statistic uses Newey-West standard errors with ``h - 1`` lags instead of assuming independence
(which would overstate significance by roughly ``sqrt(h)``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_ic(frame: pd.DataFrame, features: list[str], label: str = "label", min_names: int = 5) -> pd.DataFrame:
    """Date x feature table of cross-sectional Spearman correlations with the label.

    Dates with fewer than ``min_names`` symbols are left out.
    """
    data = frame[features + [label]].dropna()
    ranks = data.groupby(level="date").rank()
    centred = ranks - ranks.groupby(level="date").transform("mean")
    y = centred[label]
    by_date = centred.index.get_level_values("date")
    cov = centred[features].mul(y, axis=0).groupby(by_date).sum()
    var_f = (centred[features] ** 2).groupby(by_date).sum()
    var_y = (y ** 2).groupby(by_date).sum()
    ic = cov.div(np.sqrt(var_f.mul(var_y, axis=0)))
    counts = data.groupby(level="date").size()
    return ic[counts.reindex(ic.index) >= min_names]


def newey_west_t(x: pd.Series | np.ndarray, lags: int) -> float:
    """t-statistic of the mean of ``x`` with Newey-West (Bartlett kernel) standard errors."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    if n < 2:
        return float("nan")
    e = x - x.mean()
    variance = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        variance += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    if variance <= 0:
        return float("nan")
    return float(x.mean() / np.sqrt(variance / n))


def ic_summary(frame: pd.DataFrame, features: list[str], horizon: int, label: str = "label",
               min_names: int = 5) -> pd.DataFrame:
    """One row per feature: mean IC, Newey-West t-statistic, share of dates with a positive IC."""
    ic = daily_ic(frame, features, label, min_names)
    rows = []
    for f in features:
        series = ic[f].dropna()
        rows.append({
            "feature": f,
            "mean_ic": series.mean(),
            "t_stat": newey_west_t(series, max(horizon - 1, 0)),
            "positive": (series > 0).mean(),
            "dates": len(series),
        })
    out = pd.DataFrame(rows)
    return out.reindex(out["t_stat"].abs().sort_values(ascending=False).index).reset_index(drop=True)
