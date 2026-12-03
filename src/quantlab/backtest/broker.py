"""A simulated broker that executes market-on-open orders.

* An order executes at the open of its session, never earlier. Orders are decided at a close, so
  the earliest session is the next one, plus any extra ``delay`` the backtest sets.
* While an order waits, a split going ex changes its share count, as an exchange adjusts resting
  orders: 100 shares decided before a 2-for-1 split become 200 shares at the post-split price.
* An order trades at most ``participation`` of the stock's average daily dollar volume. The rest is
  cancelled: these are day orders, and the strategy tries again at its next decision.
* The price moves against the order by half the spread plus square-root market impact, both from
  the cost model, and commission is charged per fill.
* No bar that session (a trading halt), or too little history to know the stock's volume and
  volatility: cancelled, and the engine tries again after the close.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .costs import CostModel
from .events import Fill
from .feed import DataFeed


@dataclass(kw_only=True)
class Order:
    id: int
    symbol: str
    quantity: float              # signed shares, positive to buy
    decided: pd.Timestamp        # the close at which the strategy decided
    session: int                 # the session whose open it executes at
    filled: float = 0.0
    status: str = "pending"      # pending, then filled, partial or cancelled
    note: str = ""


class SimulatedBroker:
    def __init__(self, feed: DataFeed, costs: CostModel, participation: float | None = 0.05,
                 fractional: bool = False):
        self.feed = feed
        self.costs = costs
        self.participation = participation
        self.fractional = fractional
        self.pending: list[Order] = []
        self.orders: list[Order] = []

    def submit(self, order: Order) -> None:
        self.pending.append(order)
        self.orders.append(order)

    def pending_quantity(self, symbol: str) -> float:
        return sum(o.quantity for o in self.pending if o.symbol == symbol)

    def pending_by_symbol(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for o in self.pending:
            totals[o.symbol] = totals.get(o.symbol, 0.0) + o.quantity
        return totals

    def execute(self, session: int, time: pd.Timestamp) -> list[Fill]:
        """Fills for the orders due at this session's open."""
        if self.feed.split_days[session]:
            for order in self.pending:
                order.quantity *= self.feed.split[session, self.feed.column[order.symbol]]
        due = [o for o in self.pending if o.session <= session]
        self.pending = [o for o in self.pending if o.session > session]
        fills = (self._match(order, session, time) for order in due)
        return [f for f in fills if f is not None]

    def cancel_all(self, note: str) -> None:
        for order in self.pending:
            self._cancel(order, note)
        self.pending = []

    def _cancel(self, order: Order, note: str) -> None:
        order.status, order.note = "cancelled", note

    def _match(self, order: Order, i: int, time: pd.Timestamp) -> Fill | None:
        feed = self.feed
        j = feed.column[order.symbol]
        if not feed.traded[i, j]:
            self._cancel(order, "no bar")
            return None
        reference = feed.open[i, j]
        sigma, adv = feed.sigma[i, j], feed.adv[i, j]
        wanted = order.quantity if self.fractional else float(np.trunc(order.quantity))
        quantity = wanted
        if self.participation is not None:
            if not adv > 0:
                self._cancel(order, "not enough history")
                return None
            quantity = float(np.sign(wanted) * min(abs(wanted), self.participation * adv / reference))
            if not self.fractional:
                quantity = float(np.trunc(quantity))
        if quantity == 0:
            self._cancel(order, "less than one share allowed")
            return None
        value = abs(quantity) * reference
        spread, impact = self.costs.slippage(value, sigma, adv)
        if np.isnan(impact):
            self._cancel(order, "not enough history")
            return None
        side = 1.0 if quantity > 0 else -1.0
        price = reference * (1 + side * (spread + impact))
        order.filled = quantity
        order.status = "filled" if quantity == wanted else "partial"
        return Fill(time=time, order_id=order.id, symbol=order.symbol, quantity=quantity, price=price,
                    reference=reference, commission=self.costs.commission(quantity, quantity * price),
                    spread_cost=value * spread, impact_cost=value * impact)
