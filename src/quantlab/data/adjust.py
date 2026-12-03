"""Split and dividend adjustment, the CRSP way.

Backward, multiplicative adjustment: the most recent prices are left as traded and every earlier
price is scaled down, so the adjusted series has no jumps at splits or ex-dividend dates.

For each corporate action with ex-date ``d``:

* a split with ratio ``s`` (4.0 for 4-for-1) has factor ``1 / s``
* a cash dividend ``D`` has factor ``1 - D / C``, where ``C`` is the close on the last trading day
  before ``d`` (on the post-split share basis if a split also goes ex on ``d``)

and the adjustment for a bar on day ``t`` is the product of the factors of all actions with
ex-date strictly after ``t``.

On a day with no corporate action the adjusted return equals the as-traded return exactly. Across
an ex-dividend date it is ``C_t / (C_{t-1} - D)``: the convention Yahoo and CRSP use for adjusted
prices, kept so our numbers can be checked against theirs. A shareholder's exact total return that
day is ``(C_t + D) / C_{t-1}``; the two differ only by a second-order term (about ``D/C`` times the
day's return). The catalog's ``returns`` view therefore computes the exact total return directly
from prices and actions, and that is what labels and backtests use.

This module is the readable reference implementation, used by the loader and the tests. The DuckDB
catalog computes the same numbers in SQL with window functions, and a test checks they agree.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import DIVIDEND, SPLIT


def _suffix_product(event_dates: np.ndarray, factors: np.ndarray, bar_dates: np.ndarray) -> np.ndarray:
    """For each bar date t, the product of the factors of events dated strictly after t."""
    if len(event_dates) == 0:
        return np.ones(len(bar_dates))
    order = np.argsort(event_dates, kind="stable")
    event_dates, factors = event_dates[order], factors[order]
    suffix = np.ones(len(factors) + 1)
    suffix[:-1] = np.cumprod(factors[::-1])[::-1]
    first_after = np.searchsorted(event_dates, bar_dates, side="right")
    return suffix[first_after]


def split_factor(bar_dates: pd.Series, actions: pd.DataFrame) -> np.ndarray:
    """``S(t)``: product of split ratios with ex-date after ``t``. Raw price / S = split-adjusted price."""
    splits = actions[actions["kind"] == SPLIT]
    return _suffix_product(
        splits["date"].to_numpy("datetime64[ns]"),
        splits["value"].to_numpy(float),
        pd.to_datetime(bar_dates).to_numpy("datetime64[ns]"),
    )


def dividend_event_factors(bars: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """One row per dividend that can be priced: ex-date and its factor ``1 - D / C``.

    A dividend with no earlier bar (so no previous close) is left out: it cannot be priced and
    has no earlier prices to adjust anyway.
    """
    bars = bars.sort_values("date")
    dividends = actions[actions["kind"] == DIVIDEND].sort_values("date")
    if dividends.empty or bars.empty:
        return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "factor": pd.Series(dtype=float)})

    bar_dates = pd.to_datetime(bars["date"]).to_numpy("datetime64[ns]")
    closes = bars["close"].to_numpy(float)
    ex_dates = pd.to_datetime(dividends["date"]).to_numpy("datetime64[ns]")
    prev = np.searchsorted(bar_dates, ex_dates, side="left") - 1
    ok = prev >= 0

    splits = actions[actions["kind"] == SPLIT]
    same_day_split = (
        splits.assign(date=pd.to_datetime(splits["date"])).groupby("date")["value"].prod()
        if not splits.empty else pd.Series(dtype=float)
    )
    ratio = pd.Series(ex_dates).map(same_day_split).fillna(1.0).to_numpy(float)

    prev_close = np.where(ok, closes[np.clip(prev, 0, None)], np.nan) / ratio
    factor = 1.0 - dividends["value"].to_numpy(float) / prev_close
    return pd.DataFrame({"date": ex_dates[ok], "factor": factor[ok]})


def total_return_factor(bars: pd.DataFrame, actions: pd.DataFrame) -> np.ndarray:
    """``F(t)``: multiply an as-traded price by this to get the split- and dividend-adjusted price."""
    bar_dates = pd.to_datetime(bars["date"]).to_numpy("datetime64[ns]")
    splits = actions[actions["kind"] == SPLIT]
    dividends = dividend_event_factors(bars, actions)
    event_dates = np.concatenate([
        pd.to_datetime(splits["date"]).to_numpy("datetime64[ns]"),
        dividends["date"].to_numpy("datetime64[ns]"),
    ])
    factors = np.concatenate([1.0 / splits["value"].to_numpy(float), dividends["factor"].to_numpy(float)])
    return _suffix_product(event_dates, factors, bar_dates)


def adjusted(bars: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """Bars with ``adj_open/high/low/close`` (total return) and split-adjusted ``adj_volume`` added."""
    out = bars.sort_values("date").reset_index(drop=True).copy()
    f = total_return_factor(out, actions)
    for c in ["open", "high", "low", "close"]:
        out[f"adj_{c}"] = out[c] * f
    out["adj_volume"] = out["volume"] * split_factor(out["date"], actions)
    return out
