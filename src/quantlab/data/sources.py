"""Where data comes from. A source answers one question: "what are the bars and corporate actions
for this symbol between these dates?", always in as-traded terms (see :mod:`quantlab.data.schema`).

Sources:

* :class:`SyntheticSource`: deterministic random-walk prices with splits and dividends. Used by the
  tests and for offline demos, so nothing needs the network.
* :class:`quantlab.data.yahoo.YahooSource`: free daily data from Yahoo Finance.
* (Stage 5) a recorder for the exchange's own market data feed.
"""

from __future__ import annotations

import zlib
from typing import Protocol

import numpy as np
import pandas as pd

from .schema import DIVIDEND, SPLIT, SymbolData


class Source(Protocol):
    name: str

    def fetch(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> SymbolData:
        """Bars with ``start <= date <= end`` and the symbol's corporate actions."""
        ...


class SyntheticSource:
    """Geometric Brownian motion prices on weekdays, with realistic corporate actions.

    * The stock splits (2-, 3- or 4-for-1) the day after its price first closes above
      ``split_above``, so long histories contain several splits.
    * It pays a quarterly dividend of ``dividend_yield / 4`` of the price, and the price drops by
      the dividend on the ex-date, as a real stock's does.

    Each symbol's whole history is generated from ``(seed, symbol)`` alone, so asking for any window
    of it, in any order, always gives the same numbers: incremental updates line up exactly.
    """

    name = "synthetic"

    FIRST_DAY = pd.Timestamp("1995-01-02")
    LAST_DAY = pd.Timestamp("2035-12-31")

    def __init__(self, seed: int = 7, drift: float = 0.08, volatility: float = 0.25,
                 dividend_yield: float = 0.02, split_above: float = 400.0, start_price: float = 50.0):
        self.seed = seed
        self.drift = drift
        self.volatility = volatility
        self.dividend_yield = dividend_yield
        self.split_above = split_above
        self.start_price = start_price
        self._cache: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}

    def fetch(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> SymbolData:
        bars, actions = self.history(symbol)
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        window = bars[(bars["date"] >= start) & (bars["date"] <= end)].reset_index(drop=True)
        known = actions[actions["date"] <= end].reset_index(drop=True)  # no actions from the future
        return SymbolData(symbol, start, end, window, known)

    def history(self, symbol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        if symbol not in self._cache:
            self._cache[symbol] = self._generate(symbol)
        return self._cache[symbol]

    def _generate(self, symbol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        rng = np.random.default_rng([self.seed, zlib.crc32(symbol.encode())])
        dates = pd.bdate_range(self.FIRST_DAY, self.LAST_DAY)
        n = len(dates)
        dt = 1 / 252
        vol = self.volatility * rng.uniform(0.6, 1.4)
        log_returns = (self.drift - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * rng.standard_normal(n)

        close = np.empty(n)
        opens = np.empty(n)
        price = self.start_price * rng.uniform(0.5, 2.0)
        actions = []
        split_pending = False
        for i in range(n):
            if split_pending:
                ratio = float(rng.choice([2.0, 3.0, 4.0]))
                actions.append((dates[i], SPLIT, ratio))
                price /= ratio
                split_pending = False
            if i > 0 and i % 63 == 0:
                dividend = round(price * self.dividend_yield / 4, 4)
                actions.append((dates[i], DIVIDEND, dividend))
                price -= dividend
            gap = np.exp(vol * np.sqrt(dt) * 0.3 * rng.standard_normal())
            opens[i] = price * gap
            price *= np.exp(log_returns[i])
            close[i] = price
            if price > self.split_above:
                split_pending = True

        intraday = np.abs(rng.standard_normal((2, n))) * vol * np.sqrt(dt) * 0.6
        high = np.maximum(opens, close) * np.exp(intraday[0])
        low = np.minimum(opens, close) * np.exp(-intraday[1])
        volume = (rng.lognormal(mean=13.5, sigma=0.4, size=n)).astype(np.int64)

        bars = pd.DataFrame({
            "date": dates.as_unit("ns"),  # same resolution on pandas 2 and 3
            "open": opens.round(4), "high": high.round(4), "low": low.round(4), "close": close.round(4),
            "volume": volume,
        })
        actions_df = pd.DataFrame(actions, columns=["date", "kind", "value"])
        actions_df["date"] = pd.to_datetime(actions_df["date"]).astype("datetime64[ns]")
        return bars, actions_df
