"""Runs a strategy through the market, one event at a time.

:class:`Backtest` wires the pieces together. The :class:`DataFeed` replays the sessions; at each
close the strategy decides through a :class:`Context`; decisions become market-on-open orders; the
:class:`SimulatedBroker` fills them with costs; the :class:`Portfolio` keeps the books.

A decision sets target positions, in shares, which stand until the strategy decides again. Orders
are day orders capped at a share of each stock's volume, so a large rebalance can take several
sessions: after every close the engine orders whatever the standing targets still need, the way a
trading desk works a big order. Because targets are shares rather than weights, a portfolio drifts
with the market between decisions instead of being rebalanced every day.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .broker import Order, SimulatedBroker
from .costs import CostModel
from .events import CLOSE, OPEN, EventQueue, Fill, OrderSubmitted, SessionClose, SessionOpen
from .feed import DataFeed, Signals
from .metrics import daily_returns, deflated_sharpe, returns_before_costs, sharpe_ratio, summarize
from .portfolio import Portfolio
from .strategy import Context, Strategy

FILL_COLUMNS = ["time", "order_id", "symbol", "quantity", "price", "reference", "commission",
                "spread_cost", "impact_cost"]
ORDER_COLUMNS = ["id", "symbol", "quantity", "decided", "session", "filled", "status", "note"]


class Backtest:
    """One strategy over one stretch of the data.

    * ``capital`` dollars start in cash, which earns and pays no interest.
    * Orders execute at the open ``1 + delay`` sessions after the close that decided them.
    * ``participation`` caps each fill at that fraction of the stock's average daily dollar volume
      (``None`` for no cap). Shares are whole, with cash in lieu of split fractions, unless
      ``fractional``.
    * Changes worth less than ``min_trade`` of equity are skipped, except exits.
    * A decision whose gross exposure (longs plus shorts) is above ``max_gross`` is scaled down.
    * ``benchmark`` (when it is in the data) is what alpha and beta are measured against.

    ``data`` is a panel or a prebuilt :class:`DataFeed` (share one across many backtests);
    ``signals`` is a frame of precomputed signals indexed by ``(date, symbol)``, or a
    :class:`Signals` built on the same feed.
    """

    def __init__(self, data: pd.DataFrame | DataFeed, strategy: Strategy, *,
                 signals: pd.DataFrame | Signals | None = None, costs: CostModel | None = None,
                 capital: float = 1_000_000.0, start=None, end=None, delay: int = 0,
                 participation: float | None = 0.05, fractional: bool = False, min_trade: float = 0.001,
                 max_gross: float | None = 1.0, benchmark: str | None = "SPY", window: int = 21):
        self.feed = data if isinstance(data, DataFeed) else DataFeed(data, window)
        if isinstance(signals, Signals):
            if not signals.matches(self.feed):
                raise ValueError("the signals were built on a different feed")
        elif signals is not None:
            signals = Signals(signals, self.feed)
        if not capital > 0:
            raise ValueError("capital must be positive")
        if delay < 0:
            raise ValueError("delay cannot be negative")
        if participation is not None and not participation > 0:
            raise ValueError("participation must be positive, or None for no cap")
        self.strategy = strategy
        self.signals = signals
        self.costs = CostModel() if costs is None else costs
        self.capital = float(capital)
        self.delay = int(delay)
        self.participation = participation
        self.fractional = fractional
        self.min_trade = min_trade
        self.max_gross = max_gross
        self.benchmark = benchmark if benchmark in self.feed.column else None
        sessions = self.feed.sessions
        self.first = 0 if start is None else int(sessions.searchsorted(pd.Timestamp(start)))
        self.last = len(sessions) - 1 if end is None else int(sessions.searchsorted(pd.Timestamp(end), side="right")) - 1
        if self.first > self.last:
            raise ValueError("no sessions between start and end")
        self._handlers = {SessionOpen: self._on_open, Fill: self._on_fill,
                          SessionClose: self._on_close, OrderSubmitted: self._on_order}

    # ------------------------------------------------------------------ running

    def run(self) -> "Result":
        feed = self.feed
        self.portfolio = Portfolio(feed.symbols, self.capital)
        self.broker = SimulatedBroker(feed, self.costs, self.participation, self.fractional)
        self.queue = EventQueue()
        self.targets: dict[int, float] = {}          # column -> target shares
        self.fills: list[Fill] = []
        self._ids = itertools.count(1)
        self.strategy.reset()
        for i in range(self.first, self.last + 1):
            date = feed.dates[i]
            self.queue.push(SessionOpen(time=date + OPEN, session=i))
            self.queue.push(SessionClose(time=date + CLOSE, session=i))
            while self.queue:
                event = self.queue.pop()
                self._handlers[type(event)](event)
        self.broker.cancel_all("backtest ended")
        return self._result()

    def signal_row(self, name: str, session: int) -> np.ndarray:
        if self.signals is None:
            raise ValueError(f"{self.strategy.name} needs the signal {name!r}, but the backtest has no signals")
        return self.signals.row(name, session)

    # ------------------------------------------------------------------ events

    def _on_open(self, event: SessionOpen) -> None:
        i = event.session
        feed = self.feed
        if feed.action_days[i]:
            split = feed.split[i]
            self.portfolio.apply_corporate_actions(split, feed.dividend[i], None if self.fractional else feed.open[i])
            for j in self.targets:                     # standing targets follow splits too
                self.targets[j] *= split[j]
        for fill in self.broker.execute(i, event.time):
            self.queue.push(fill)

    def _on_fill(self, fill: Fill) -> None:
        self.portfolio.apply_fill(fill)
        self.fills.append(fill)

    def _on_close(self, event: SessionClose) -> None:
        i = event.session
        feed, book = self.feed, self.portfolio
        prices = feed.last_close[i]
        book.charge_borrow(prices, self.costs.borrow_rate())
        book.mark(feed.dates[i], prices)
        decision = self.strategy.decide(Context(self, i, i - self.first))
        if decision is not None:
            self._set_targets(decision, i)
        for order in self._orders(i):
            self.queue.push(OrderSubmitted(time=event.time, order=order))

    def _on_order(self, event: OrderSubmitted) -> None:
        self.broker.submit(event.order)

    # ------------------------------------------------------------------ sizing

    def _set_targets(self, decision: Mapping[str, float], i: int) -> None:
        """Target shares from target weights, sized at today's close."""
        feed, book = self.feed, self.portfolio
        weights: dict[int, float] = {}
        for symbol, weight in decision.items():
            if symbol not in feed.column:
                raise KeyError(f"{self.strategy.name} chose {symbol}, which is not in the data")
            if not math.isfinite(weight):
                raise ValueError(f"{self.strategy.name} gave {symbol} a weight of {weight}")
            weights[feed.column[symbol]] = float(weight)
        gross = sum(abs(w) for w in weights.values())
        if self.max_gross is not None and gross > self.max_gross:
            weights = {j: w * self.max_gross / gross for j, w in weights.items()}
        equity = max(book.equity, 0.0)                     # a book that has lost everything winds down
        targets = dict.fromkeys(self.targets, 0.0)          # whatever is no longer chosen goes to zero
        targets.update(dict.fromkeys(np.flatnonzero(book.shares).tolist(), 0.0))
        for j, w in weights.items():
            if w == 0:
                continue
            price = feed.last_close[i, j]
            if not price > 0:
                raise ValueError(f"cannot size {feed.symbols[j]} on {feed.sessions[i].date()}: no price yet")
            shares = w * equity / price
            targets[j] = shares if self.fractional else float(math.trunc(shares))
        self.targets = targets

    def _orders(self, i: int) -> list[Order]:
        """Orders for whatever the standing targets still need, net of orders already working."""
        feed, book = self.feed, self.portfolio
        working = self.broker.pending_by_symbol()
        orders = []
        for j in sorted(self.targets):
            symbol = feed.symbols[j]
            goal = self.targets[j] if self.fractional else math.trunc(self.targets[j])
            pending = working.get(symbol, 0.0)
            held = float(book.shares[j])
            delta = goal - held - pending
            if not self.fractional:
                delta = math.trunc(delta)
            if delta == 0:
                if goal == 0 and held == 0 and pending == 0:
                    del self.targets[j]                     # done with this symbol
                continue
            if goal != 0 and abs(delta) * feed.last_close[i, j] < self.min_trade * book.equity:
                continue
            orders.append(Order(id=next(self._ids), symbol=symbol, quantity=float(delta),
                                decided=feed.dates[i], session=i + 1 + self.delay))
        return orders

    # ------------------------------------------------------------------ results

    def _result(self) -> "Result":
        feed = self.feed
        daily = pd.DataFrame(self.portfolio.records).set_index("date")
        trades = pd.DataFrame([{k: getattr(f, k) for k in FILL_COLUMNS} for f in self.fills], columns=FILL_COLUMNS)
        sessions = feed.sessions

        def when(session: int):
            return feed.dates[session] if session < len(sessions) else pd.NaT

        orders = pd.DataFrame([{"id": o.id, "symbol": o.symbol, "quantity": o.quantity, "decided": o.decided,
                                "session": when(o.session), "filled": o.filled, "status": o.status,
                                "note": o.note} for o in self.broker.orders], columns=ORDER_COLUMNS)
        orders["session"] = pd.to_datetime(orders["session"])
        benchmark = None
        if self.benchmark is not None:
            benchmark = feed.total_returns(self.benchmark).reindex(daily.index[1:])
        info = {
            "strategy": self.strategy.name, "params": self.strategy.params(),
            "start": daily.index[0].date().isoformat(), "end": daily.index[-1].date().isoformat(),
            "capital": self.capital, "costs": self.costs.to_dict(), "delay": self.delay,
            "participation": self.participation, "fractional": self.fractional,
            "min_trade": self.min_trade, "max_gross": self.max_gross, "benchmark": self.benchmark,
            "window": feed.window, "symbols": feed.symbols,
        }
        return Result(daily, trades, orders, benchmark, info)


@dataclass
class Result:
    daily: pd.DataFrame                 # per session: equity, cash, exposure, traded value, dividends, costs
    trades: pd.DataFrame                # one row per fill
    orders: pd.DataFrame                # every order, and how it ended
    benchmark: pd.Series | None         # the benchmark's total returns over the same sessions
    info: dict

    @property
    def equity(self) -> pd.Series:
        return self.daily["equity"]

    @property
    def returns(self) -> pd.Series:
        """Session returns after costs."""
        return daily_returns(self.daily)

    @property
    def returns_before_costs(self) -> pd.Series:
        return returns_before_costs(self.daily)

    def metrics(self) -> dict:
        return summarize(self.daily, self.benchmark)

    def save(self, path: str | Path) -> Path:
        """Writes the result to a directory of Parquet files plus ``info.json``."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        daily = self.daily.copy()
        if self.benchmark is not None:
            daily["benchmark"] = self.benchmark
        daily.to_parquet(path / "daily.parquet")
        self.trades.to_parquet(path / "trades.parquet", index=False)
        self.orders.to_parquet(path / "orders.parquet", index=False)
        (path / "info.json").write_text(json.dumps(self.info, indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Result":
        path = Path(path)
        daily = pd.read_parquet(path / "daily.parquet")
        benchmark = None
        if "benchmark" in daily.columns:
            benchmark = daily.pop("benchmark").iloc[1:]
        info = json.loads((path / "info.json").read_text(encoding="utf-8"))
        if benchmark is not None:
            benchmark.name = info.get("benchmark")
        return cls(daily, pd.read_parquet(path / "trades.parquet"), pd.read_parquet(path / "orders.parquet"),
                   benchmark, info)


def sweep(data: pd.DataFrame | DataFeed, strategies: Iterable[Strategy], *,
          signals: pd.DataFrame | Signals | None = None, window: int = 21, **settings) -> pd.DataFrame:
    """Runs every strategy on the same data with the same settings: one row of metrics each.

    Trying many strategies and keeping the best is how backtests overfit, so each row also gets
    its **deflated Sharpe ratio**: the probability that its true Sharpe ratio beats the best one
    pure luck would produce among this many trials, given how much the trials' Sharpe ratios
    vary. Variants of one idea are correlated, so counting each as a full trial is conservative.
    """
    feed = data if isinstance(data, DataFeed) else DataFeed(data, window)
    if signals is not None and not isinstance(signals, Signals):
        signals = Signals(signals, feed)
    rows, returns = [], []
    for strategy in strategies:
        result = Backtest(feed, strategy, signals=signals, **settings).run()
        rows.append({"strategy": strategy.name, **result.metrics()})
        returns.append(result.returns)
    if not rows:
        raise ValueError("no strategies to run")
    table = pd.DataFrame(rows).set_index("strategy")
    trial_sharpes = [sharpe_ratio(r) for r in returns]
    table["deflated_sharpe"] = [deflated_sharpe(r, trial_sharpes) for r in returns]
    table["trials"] = len(rows)
    return table
