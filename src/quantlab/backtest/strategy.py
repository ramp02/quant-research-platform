"""Strategies decide target weights at a close, seeing only what was known by then.

A strategy returns a mapping from symbol to target weight (a fraction of equity; negative is
short) for the whole book, so a symbol it leaves out is sold, or ``None`` to let the last decision
stand. The engine turns targets into orders for the next open. Everything a strategy can see comes through :class:`Context`, which only ever reads data up
to the current session: there is no way to ask it for tomorrow.

The same interface will run live in Stage 6, with the context fed by the online feature engine.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Mapping

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .engine import Backtest


class Context:
    def __init__(self, engine: "Backtest", session: int, step: int):
        self._engine = engine
        self.session = session                       # index into the feed's sessions
        self.step = step                             # sessions since the backtest started
        self.date: pd.Timestamp = engine.feed.dates[session]

    @property
    def equity(self) -> float:
        return self._engine.portfolio.equity

    @property
    def cash(self) -> float:
        return self._engine.portfolio.cash

    def _series(self, row: np.ndarray, only_traded: bool = True) -> pd.Series:
        feed = self._engine.feed
        keep = np.isfinite(row) & (feed.traded[self.session] if only_traded else True)
        return pd.Series(row[keep], index=feed.names[keep])

    def prices(self) -> pd.Series:
        """Today's closes, for the symbols that traded today."""
        return self._series(self._engine.feed.close[self.session])

    def positions(self) -> pd.Series:
        """Shares held, for the symbols held."""
        shares = self._engine.portfolio.shares
        return pd.Series(shares[shares != 0], index=self._engine.feed.names[shares != 0])

    def weights(self) -> pd.Series:
        """Market value of each holding as a fraction of equity."""
        book = self._engine.portfolio
        w = book.weights(self._engine.feed.last_close[self.session])
        return pd.Series(w[w != 0], index=self._engine.feed.names[w != 0])

    def history(self, field: str = "close", bars: int = 1) -> pd.DataFrame:
        """The last ``bars`` sessions of a field, up to and including today."""
        return self._engine.feed.history(field, self.session, bars)

    def signal(self, name: str) -> pd.Series:
        """Today's values of a precomputed signal (a feature, or a model's prediction), for the
        symbols that traded today and have a value."""
        return self._series(self._engine.signal_row(name, self.session))


class Strategy(ABC):
    """Base class: ``decide`` is called at every close of the backtest."""

    @abstractmethod
    def decide(self, ctx: Context) -> Mapping[str, float] | None: ...

    def reset(self) -> None:
        """Called before every run, so the same strategy object can run again from scratch."""

    def params(self) -> dict:
        return {}

    @property
    def name(self) -> str:
        args = " ".join(f"{k}={v}" for k, v in self.params().items())
        return f"{type(self).__name__} {args}".strip()


class BuyAndHold(Strategy):
    """Buys equal amounts of ``symbols`` and holds them.

    Until the first purchase fills it decides again at every close, so the share count is sized at
    recent prices even when the first sessions cannot trade. Dividends arrive as cash; once the
    uninvested cash passes ``reinvest`` of equity it is reinvested in proportion to the holdings,
    as a dividend reinvestment plan would (``None`` keeps the cash).
    """

    def __init__(self, symbols: str | list[str] = "SPY", reinvest: float | None = 0.01):
        self.symbols = [symbols] if isinstance(symbols, str) else list(symbols)
        self.reinvest = reinvest

    def decide(self, ctx: Context) -> Mapping[str, float] | None:
        held = ctx.weights()
        if held.empty:
            available = [s for s in self.symbols if s in ctx.prices().index]
            return {s: 1 / len(available) for s in available} if available else None
        invested = float(held.sum())
        if self.reinvest is not None and 0 < invested < 1 - self.reinvest:
            return (held / invested).to_dict()
        return None

    def params(self) -> dict:
        return {"symbols": ",".join(self.symbols)}


class EqualWeight(Strategy):
    """Equal weights in every universe symbol, rebalanced every ``every`` sessions."""

    def __init__(self, universe: list[str] | None = None, every: int = 21, exclude: tuple[str, ...] = ("SPY",)):
        self.universe = universe
        self.every = every
        self.exclude = set(exclude)

    def decide(self, ctx: Context) -> Mapping[str, float] | None:
        if ctx.step % self.every:
            return None
        names = [s for s in ctx.prices().index
                 if s not in self.exclude and (self.universe is None or s in self.universe)]
        return {s: 1 / len(names) for s in names} if names else None

    def params(self) -> dict:
        return {"every": self.every}


class RankStrategy(Strategy):
    """Ranks the universe by a signal every ``every`` sessions: equal weights long in the ``top``
    names, and short in the ``bottom`` names (0 for long-only). ``low=True`` buys the lowest values
    instead (a reversal or low-risk signal). Long-short books are dollar-neutral, half the gross
    exposure on each side."""

    def __init__(self, signal: str, top: int = 6, bottom: int = 0, every: int = 21, low: bool = False,
                 gross: float = 1.0, universe: list[str] | None = None, exclude: tuple[str, ...] = ("SPY",)):
        if top < 1 or bottom < 0:
            raise ValueError("need at least one long position, and no negative short count")
        self.signal, self.top, self.bottom, self.every, self.low = signal, top, bottom, every, low
        self.gross = gross
        self.universe = universe
        self.exclude = set(exclude)

    def decide(self, ctx: Context) -> Mapping[str, float] | None:
        if ctx.step % self.every:
            return None
        values = ctx.signal(self.signal)
        keep = ~values.index.isin(list(self.exclude))
        if self.universe is not None:
            keep &= values.index.isin(self.universe)
        values = values[keep]
        if len(values) < self.top + self.bottom:
            return {}                                       # not enough names: stay flat
        # best first; ties broken by symbol so a run never depends on hash order
        ordered = values.sort_index().sort_values(ascending=self.low, kind="stable")
        long_gross = self.gross / 2 if self.bottom else self.gross
        weights = {s: long_gross / self.top for s in ordered.index[:self.top]}
        if self.bottom:
            weights.update({s: -(self.gross / 2) / self.bottom for s in ordered.index[-self.bottom:]})
        return weights

    def params(self) -> dict:
        p = {"signal": self.signal, "top": self.top, "bottom": self.bottom, "every": self.every}
        if self.low:
            p["low"] = True
        return p
