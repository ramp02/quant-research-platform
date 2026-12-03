"""Events, and the queue that puts them in time order.

The backtester is event-driven: the market, the strategy, the broker and the portfolio talk only
through events, processed strictly in time order. Every session produces:

==========  ================  ==============================================================
09:30       SessionOpen       corporate actions take effect, then queued orders execute
09:30       Fill              one per execution: the portfolio pays or receives cash
16:00       SessionClose      positions are marked to the close, then the strategy decides
16:00       OrderSubmitted    each decision becomes an order for a later session's open
==========  ================  ==============================================================

A decision is an event at 16:00 and executions happen at 09:30, so an order can never fill at a
price that was known when it was decided: the next open is the earliest fill, the same timing the
Stage 2 labels assume. Stage 5 adds order-book events to this queue, and Stage 6 swaps the
simulated broker for the exchange without touching strategies.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import pandas as pd

if TYPE_CHECKING:
    from .broker import Order

OPEN = pd.Timedelta(hours=9, minutes=30)
CLOSE = pd.Timedelta(hours=16)


@dataclass(frozen=True, kw_only=True)
class Event:
    time: pd.Timestamp
    priority: ClassVar[int] = 0       # breaks ties between events at the same time


@dataclass(frozen=True, kw_only=True)
class SessionOpen(Event):
    session: int
    priority: ClassVar[int] = 0


@dataclass(frozen=True, kw_only=True)
class Fill(Event):
    order_id: int
    symbol: str
    quantity: float          # signed shares: positive bought, negative sold
    price: float             # paid per share, including half the spread and the market impact
    reference: float         # the open the order executed against
    commission: float
    spread_cost: float
    impact_cost: float
    priority: ClassVar[int] = 1


@dataclass(frozen=True, kw_only=True)
class SessionClose(Event):
    session: int
    priority: ClassVar[int] = 2


@dataclass(frozen=True, kw_only=True)
class OrderSubmitted(Event):
    order: Order
    priority: ClassVar[int] = 3


class EventQueue:
    """Events in order of time, then priority, then arrival."""

    def __init__(self) -> None:
        self._heap: list = []
        self._arrival = itertools.count()

    def push(self, event: Event) -> None:
        heapq.heappush(self._heap, (event.time, event.priority, next(self._arrival), event))

    def pop(self) -> Event:
        return heapq.heappop(self._heap)[-1]

    def __len__(self) -> int:
        return len(self._heap)
