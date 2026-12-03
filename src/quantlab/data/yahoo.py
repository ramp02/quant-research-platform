"""Free daily data from Yahoo Finance (through the ``yfinance`` package), converted to as-traded terms.

**Yahoo's "unadjusted" prices are not as traded.** Even with ``auto_adjust=False``, Yahoo's Open,
High, Low, Close, Volume and dividend amounts are already adjusted for every split up to today. For
example it reports AAPL's close on 28 August 2020 as about $125, but AAPL actually closed at $499.23
that day: it split 4-for-1 on 31 August. Worse, the numbers change every time the company splits
again, so the same day's "close" differs between two downloads a year apart.

:func:`normalize` undoes this. With ``S(t)`` the product of all split ratios with an ex-date after
``t``, the as-traded close is ``yahoo_close * S(t)``, the as-traded volume is ``yahoo_volume / S(t)``
and the as-traded dividend is ``yahoo_dividend * S(t)``. As-traded numbers never change when a new
split happens, which is what makes them safe to store.

It also checks the conversion: Yahoo's own Adj Close must have the same day-to-day ratios as the
adjusted close this package computes from the as-traded data (:mod:`quantlab.data.adjust`). The
largest relative difference is reported as ``checks["vendor_adj_close_max_rel_error"]``.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from . import adjust
from .schema import DIVIDEND, SPLIT, SymbolData, empty_actions, empty_bars

log = logging.getLogger(__name__)


def _dates(index: pd.Index) -> pd.Series:
    """Exchange-local trading dates from Yahoo's time-zone-aware timestamps."""
    index = pd.DatetimeIndex(index)
    if index.tz is not None:
        index = index.tz_localize(None)
    return pd.Series(index.normalize(), dtype="datetime64[ns]")


def normalize(symbol: str, start: pd.Timestamp, end: pd.Timestamp, history: pd.DataFrame,
              splits: pd.Series, dividends: pd.Series) -> SymbolData:
    """Turns ``Ticker.history(auto_adjust=False)``, ``Ticker.splits`` and ``Ticker.dividends``
    (full history) into as-traded bars and actions."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)

    split_actions = pd.DataFrame({"date": _dates(splits.index), "kind": SPLIT,
                                  "value": splits.to_numpy(float)})
    split_actions = split_actions[split_actions["value"] > 0]

    if history is None or history.empty:
        actions = _actions(split_actions, dividends)
        return SymbolData(symbol, start, end, empty_bars(), actions)

    h = history.dropna(subset=["Close"])
    dates = _dates(h.index)
    keep = ((dates >= start) & (dates <= end)).to_numpy()
    h, dates = h[keep], dates[keep].reset_index(drop=True)

    s = adjust.split_factor(dates, split_actions)
    bars = pd.DataFrame({
        "date": dates,
        "open": h["Open"].to_numpy(float) * s,
        "high": h["High"].to_numpy(float) * s,
        "low": h["Low"].to_numpy(float) * s,
        "close": h["Close"].to_numpy(float) * s,
        "volume": np.rint(h["Volume"].to_numpy(float) / s).astype(np.int64),
    })
    for c in ["open", "high", "low", "close"]:
        bars[c] = bars[c].round(6)

    actions = _actions(split_actions, dividends)
    data = SymbolData(symbol, start, end, bars, actions)
    if "Adj Close" in h.columns and len(bars) > 1:
        data.checks["vendor_adj_close_max_rel_error"] = _compare_adj_close(
            bars, actions, h["Adj Close"].to_numpy(float))
    return data


def _actions(split_actions: pd.DataFrame, dividends: pd.Series) -> pd.DataFrame:
    if dividends is None or len(dividends) == 0:
        div = empty_actions()
    else:
        div_dates = _dates(dividends.index)
        div = pd.DataFrame({
            "date": div_dates,
            "kind": DIVIDEND,
            "value": (dividends.to_numpy(float) * adjust.split_factor(div_dates, split_actions)).round(8),
        })
        div = div[div["value"] > 0]
    out = pd.concat([split_actions, div], ignore_index=True)
    return out.sort_values(["date", "kind"]).reset_index(drop=True)


def _compare_adj_close(bars: pd.DataFrame, actions: pd.DataFrame, vendor_adj: np.ndarray) -> float:
    """Largest relative difference between Yahoo's Adj Close and ours, both rescaled so the last
    bar is 1 (Yahoo's series is relative to today, ours to the end of the window)."""
    ours = adjust.adjusted(bars, actions)["adj_close"].to_numpy(float)
    ours = ours / ours[-1]
    theirs = vendor_adj / vendor_adj[-1]
    return float(np.nanmax(np.abs(ours / theirs - 1.0)))


class YahooSource:
    """Downloads one symbol at a time, with retries and a polite pause between requests."""

    name = "yahoo"

    def __init__(self, pause_seconds: float = 0.5, retries: int = 3):
        self.pause_seconds = pause_seconds
        self.retries = retries

    def fetch(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> SymbolData:
        import yfinance as yf

        start, end = pd.Timestamp(start), pd.Timestamp(end)
        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                ticker = yf.Ticker(symbol)
                history = ticker.history(start=start, end=end + pd.Timedelta(days=1),
                                         auto_adjust=False, actions=False, raise_errors=True)
                data = normalize(symbol, start, end, history, ticker.splits, ticker.dividends)
                time.sleep(self.pause_seconds)
                return data
            except Exception as e:  # yfinance raises many different types for network problems
                last_error = e
                wait = 2 ** attempt
                log.warning("Yahoo download of %s failed (%s), retrying in %ss", symbol, e, wait)
                time.sleep(wait)
        raise RuntimeError(f"could not download {symbol} from Yahoo") from last_error
