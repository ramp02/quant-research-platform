"""Cash, shares, and where every dollar went.

Positions are held in as-traded shares, like a brokerage account. On an ex-date, before the open
trades, a split multiplies the shares and a dividend is paid on the shares held at the previous
close (a short position pays it). So the account needs no adjusted prices at all, and its value
is exactly what the holder would have.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .events import Fill

COSTS = ("commission", "spread", "impact", "borrow")


class Portfolio:
    def __init__(self, symbols: list[str], capital: float):
        self.symbols = list(symbols)
        self.column = {s: j for j, s in enumerate(self.symbols)}
        self.capital = float(capital)
        self.cash = float(capital)
        self.shares = np.zeros(len(self.symbols))
        self.equity = float(capital)
        self.records: list[dict] = []
        self._session = self._empty()

    @staticmethod
    def _empty() -> dict:
        return dict.fromkeys(("traded", "dividends", "cash_in_lieu", *COSTS), 0.0)

    def apply_corporate_actions(self, split: np.ndarray, dividend: np.ndarray,
                                price: np.ndarray | None = None) -> None:
        """Splits and dividends going ex this session, before its open.

        With ``price`` (the session's opens), the fraction of a share a split leaves behind (101
        shares after a 3-for-2 split) is paid out in cash at that price, as brokers pay cash in
        lieu. Without it, fractional shares are kept.
        """
        shares = self.shares * split
        if price is not None:
            magnitude = np.abs(shares)
            whole = np.sign(shares) * np.floor(magnitude + 1e-9 * np.maximum(magnitude, 1.0))
            fraction = shares - whole
            odd = fraction != 0
            if odd.any():
                paid = float(fraction[odd] @ price[odd])
                self.cash += paid
                self._session["cash_in_lieu"] += paid
                shares = whole
        self.shares = shares
        paid = float(self.shares @ dividend)      # dividends are per post-split share
        self.cash += paid
        self._session["dividends"] += paid

    def apply_fill(self, fill: Fill) -> None:
        self.shares[self.column[fill.symbol]] += fill.quantity
        self.cash -= fill.quantity * fill.price + fill.commission
        s = self._session
        s["traded"] += abs(fill.quantity) * fill.reference
        s["commission"] += fill.commission
        s["spread"] += fill.spread_cost
        s["impact"] += fill.impact_cost

    def charge_borrow(self, prices: np.ndarray, rate: float) -> None:
        """One session's fee on the market value of short positions."""
        short = self.shares < 0
        fee = -float(self.shares[short] @ prices[short]) * rate
        self.cash -= fee
        self._session["borrow"] += fee

    def values(self, prices: np.ndarray) -> np.ndarray:
        held = self.shares != 0
        return np.where(held, self.shares * np.where(held, prices, 0.0), 0.0)

    def mark(self, date: pd.Timestamp, prices: np.ndarray) -> float:
        """Value everything at ``prices`` (the session's closes) and record the session."""
        values = self.values(prices)
        self.equity = self.cash + float(values.sum())
        self.records.append({
            "date": date, "equity": self.equity, "cash": self.cash,
            "long": float(values[values > 0].sum()), "short": float(values[values < 0].sum()),
            "positions": int((self.shares != 0).sum()), **self._session,
        })
        self._session = self._empty()
        return self.equity

    def weights(self, prices: np.ndarray) -> np.ndarray:
        return self.values(prices) / self.equity if self.equity else np.zeros(len(self.symbols))
