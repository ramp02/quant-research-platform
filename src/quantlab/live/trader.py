"""The trader: market data in, orders out, every step written down.

:class:`Trader` is a state machine with no clock and no sockets of its own. Its inputs are frames
(with the time each was received), clock ticks, and the exchange's replies; its outputs are order
requests and a log of events. The same class runs live (:mod:`.runner` feeds it from the exchange),
on paper (:class:`PaperBroker` fills its orders at the quotes it saw), and in the tests, so the
paper result and the live result come from one implementation of the strategy.

**The strategy.** Every 100 ms, for each symbol, the model predicts the mid's move over the next
``horizon_s`` seconds in basis points. Crossing the spread to trade it costs a whole spread for
the round trip (buy at the ask, sell at the bid), so the trader enters only when the predicted
move beats the spread with room to spare: ``|expected| >= k * spread + margin``. It enters with an
immediate-or-cancel order at the touch (plus a small allowance), holds for the horizon, and exits
the same way; a new signal in the same direction at exit time extends the hold instead of paying
the spread twice. One position per symbol, one order in flight per symbol. An exit that does not
fill is retried at the new touch, and after ``exit_tries`` misses it goes as a market order.

Risk is checked before every order and on every step (:mod:`.risk`). A position that loses
``stop_loss_bps`` is closed early; a drawdown, a loss or a run of rejects halts the trader, which
then flattens everything with market orders and trades no more.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from ..lob.features import FEATURES, SECOND
from . import protocol as p
from .feed import LiveFeatures, as_rows
from .risk import Exposure, RiskLimits, RiskManager

NF = len(FEATURES)
SPREAD_BPS = FEATURES.index("spread_bps")


@dataclass(frozen=True)
class Strategy:
    size: int = 10                    # shares per entry
    horizon_s: float = 5.0            # how long to hold: the model's horizon
    k: float = 1.0                    # enter when the expected move is at least k spreads...
    margin_bps: float = 2.0           # ...plus this
    allowance_bps: float = 3.0        # how far through the touch an immediate-or-cancel order may fill
    exit_tries: int = 3               # misses at the touch before an exit goes as a market order
    extend: bool = True               # a fresh signal the same way at exit time extends the hold

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Request:
    """An order the trader wants sent."""

    id: int
    symbol: int
    side: int                         # +1 buy, -1 sell
    kind: int                         # protocol.LIMIT or protocol.MARKET
    price: int                        # 0 for a market order
    quantity: int
    why: str                          # enter, exit, stop, flatten
    grid: int                         # the grid time it was decided on
    now: int                          # when it was decided
    bid: float
    ask: float
    mid: float
    expected: float


@dataclass(frozen=True)
class Sent:
    """From the sender: the order was written to the exchange."""

    client_order_id: int


@dataclass(frozen=True)
class Unsent:
    """From the sender: the order could not be written (the connection was gone)."""

    client_order_id: int
    why: str


@dataclass
class Order:
    request: Request
    status: str = "sent"              # sent, open, done
    filled: int = 0
    sent_perf: int | None = None


@dataclass
class Position:
    quantity: int = 0
    entry_value: int = 0              # price x shares of the fills that opened it
    entry_shares: int = 0
    exit_due: int | None = None
    misses: int = 0                   # exit orders that did not fill completely
    pending: int | None = None        # the order in flight, if any

    @property
    def entry_price(self) -> float:
        return self.entry_value / self.entry_shares if self.entry_shares else math.nan


class ModelPredictor:
    """Predictions from a :class:`.model.LiveModel`."""

    def __init__(self, model):
        self.model = model

    def __call__(self, grid: int, symbols: list[str], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        prediction = self.model.predict(X)
        return prediction, self.model.expected_bps(prediction)


class LookupPredictor:
    """Predictions looked up by ``(time, symbol)``: replays a walk-forward's out-of-sample
    predictions through the trader. Rows it has no prediction for get none, and are not traded."""

    def __init__(self, predictions, slope: float, intercept: float):
        dates = predictions.index.get_level_values("date").as_unit("ns").asi8
        self.table = dict(zip(zip(dates.tolist(), predictions.index.get_level_values("symbol")),
                              predictions.to_numpy(dtype=float)))
        self.slope, self.intercept = slope, intercept

    def __call__(self, grid: int, symbols: list[str], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        prediction = np.array([self.table.get((grid, s), np.nan) for s in symbols])
        return prediction, self.intercept + self.slope * prediction


Sender = Callable[[Request], "list | None"]


class Trader:
    """See the module's notes. ``sender`` takes each order request as soon as it is decided: live,
    it writes the order to the exchange and returns None; on paper it returns the exchange's
    replies at once. ``log`` receives every event as a dict."""

    def __init__(self, predictor, strategy: Strategy = Strategy(), limits: RiskLimits = RiskLimits(),
                 grid_ms: int = 100, sender: Sender | None = None, log: Callable[[dict], None] | None = None,
                 warmup_s: float | None = None):
        self.predictor = predictor
        self.strategy = strategy
        self.risk = RiskManager(limits)
        self.feed = LiveFeatures(grid_ms) if warmup_s is None else LiveFeatures(grid_ms, warmup_s)
        self.sender = sender or (lambda request: None)
        self.log = log or (lambda event: None)
        self.horizon = int(round(strategy.horizon_s * SECOND))
        self.now = 0
        self.cash = 0                                  # ticks x shares: + when selling, - when buying
        self.positions: dict[int, Position] = {}
        self.orders: dict[int, Order] = {}
        self.marks: dict[int, float] = {}               # the mid at the last grid step
        self.quotes: dict[int, tuple[float, float]] = {}  # bid and ask at the last grid step
        self.next_id = 1
        self.entries_until: int | None = None          # winding down: no entries from this time
        self.stats = {"rows": 0, "entries": 0, "exits": 0, "fills": 0, "blocked": 0, "volume": 0}
        self.equity_now: float = 0.0
        self.last_second: int | None = None

    # ------------------------------------------------------------------ inputs

    def on_frame(self, t: int, connection: int, text: str) -> None:
        self.now = t
        status = self.feed.on_frame(t, connection, text, self._on_grid)
        if status == "new":
            self.log({"k": "segment", "t": t, "segment": self.feed.segment, "connection": connection,
                      "warm_from": self.feed.warm_from})
        elif status == "lost":
            self._lost(t, "a frame that could not be read")

    def on_clock(self, now: int) -> None:
        self.now = now
        self.feed.on_clock(now, self._on_grid)

    def on_gap(self, now: int, why: str) -> None:
        """The market data stopped: a lost connection, or frames lost."""
        self.now = now
        self.feed.on_gap()
        self._lost(now, why)

    def _lost(self, now: int, why: str) -> None:
        """Positions cannot be managed blind, so they are closed at market; trading resumes after
        the next segment's warm-up."""
        self.log({"k": "risk", "t": now, "what": "market data lost", "detail": why})
        self.flatten(now, "market data lost")

    def on_exchange(self, wall: int, perf: int, m) -> None:
        """One reply from the exchange, stamped when it was read (wall clock and perf counter), or
        word from the sender that an order went (:class:`Sent`) or could not go (:class:`Unsent`)."""
        order = self.orders.get(getattr(m, "client_order_id", -1))
        if isinstance(m, Sent):
            if order is not None:
                order.sent_perf = perf
            self.log({"k": "sent", "id": m.client_order_id, "wall": wall, "perf": perf})
        elif isinstance(m, Unsent):
            self.log({"k": "unsent", "id": m.client_order_id, "why": m.why, "wall": wall})
            if order is not None:
                self._done(order)
        elif isinstance(m, p.Accepted):
            if order is not None and order.status == "sent":
                order.status = "open"
            self.log({"k": "ack", "id": m.client_order_id, "wall": wall, "perf": perf})
        elif isinstance(m, p.Fill):
            side = 1 if m.side == p.BUY else -1
            position = self.positions.setdefault(m.symbol, Position())
            opening = position.quantity == 0 or (position.quantity > 0) == (side > 0)
            position.quantity += side * m.quantity
            self.cash -= side * m.price * m.quantity
            if opening:
                position.entry_value += m.price * m.quantity
                position.entry_shares += m.quantity
            if position.quantity == 0:
                position.entry_value = position.entry_shares = 0
                position.exit_due, position.misses = None, 0
            self.stats["fills"] += 1
            self.stats["volume"] += m.quantity
            if order is not None:
                order.filled += m.quantity
            self.log({"k": "fill", "id": m.client_order_id, "s": m.symbol, "trade": m.trade_id, "side": side,
                      "px": m.price, "q": m.quantity, "liq": m.liquidity, "wall": wall, "perf": perf,
                      "pos": position.quantity, "cash": self.cash})
            if order is not None and order.filled >= order.request.quantity:
                self._done(order)
        elif isinstance(m, p.Cancelled):
            self.log({"k": "cancel", "id": m.client_order_id, "remaining": m.remaining,
                      "why": p.reason_name(p.CANCEL_REASONS, m.reason), "wall": wall, "perf": perf})
            if order is not None:
                self._done(order)
        elif isinstance(m, p.Rejected):
            why = p.reason_name(p.REJECT_REASONS, m.reason)
            self.log({"k": "reject", "id": m.client_order_id, "why": why, "wall": wall, "perf": perf})
            if order is not None:
                self._done(order)
            halted = self.risk.on_reject(self.now)
            if halted:
                self._halted(halted)
        else:
            self.log({"k": "message", "wall": wall, "what": repr(m)})

    def wind_down(self, now: int) -> None:
        """No new entries from now; positions still exit as planned."""
        if self.entries_until is None:
            self.entries_until = now
            self.log({"k": "wind_down", "t": now})

    def flatten(self, now: int, why: str) -> None:
        """Closes every position at market (those without an order in flight; the others are
        closed when their order finishes, on the next step). Decided now, not on a grid step, so
        ``now`` stands for the grid time too."""
        for symbol, position in sorted(self.positions.items()):
            if position.quantity != 0 and position.pending is None:
                bid, ask = self.quotes.get(symbol, (math.nan, math.nan))
                self._send(symbol, -_sign(position.quantity), abs(position.quantity), p.MARKET, 0, "flatten",
                           now, now, bid, ask, self.marks.get(symbol, math.nan), math.nan)

    def halt(self, now: int, why: str) -> None:
        reason = self.risk.halt(now, why)
        if reason:
            self._halted(reason)

    # ------------------------------------------------------------------ state

    @property
    def in_flight(self) -> int:
        return sum(1 for position in self.positions.values() if position.pending is not None)

    def equity(self) -> float:
        return self.cash + sum(q.quantity * self.marks.get(s, 0.0) for s, q in self.positions.items())

    def exposure(self) -> dict[int, Exposure]:
        out = {}
        for symbol, position in self.positions.items():
            e = Exposure(position.quantity)
            if position.pending is not None:
                request = self.orders[position.pending].request
                left = request.quantity - self.orders[position.pending].filled
                if request.side > 0:
                    e.buying = left
                else:
                    e.selling = left
            out[symbol] = e
        return out

    def flat(self) -> bool:
        return all(q.quantity == 0 for q in self.positions.values()) and self.in_flight == 0

    # ------------------------------------------------------------------ every grid step

    def _on_grid(self, g: int, rows: list) -> None:
        if not rows:
            return
        ids, X = as_rows(rows)
        names = [self.feed.symbols.get(s, str(s)) for s in ids]
        prediction, expected = self.predictor(g, names, X[:, :NF])
        lag_ms = (self.now - g) / 1e6
        age_ms = (self.now - self.feed.last_frame_ns) / 1e6 if self.feed.last_frame_ns is not None else math.inf
        for k, symbol in enumerate(ids):
            self.marks[symbol] = float(X[k, NF])
            self.quotes[symbol] = (float(X[k, NF + 1]), float(X[k, NF + 2]))
        self.equity_now = self.equity()
        halted = self.risk.on_equity(self.now, self.equity_now)
        if halted:
            self._halted(halted)
        for k, symbol in enumerate(ids):
            mid, bid, ask = (float(v) for v in X[k, NF:NF + 3])
            action = self._decide(g, symbol, mid, bid, ask, float(X[k, SPREAD_BPS]), float(expected[k]), lag_ms, age_ms)
            self.log({"k": "row", "t": g, "s": symbol, "f": [float(v) for v in X[k, :NF]], "mid": mid, "bid": bid,
                      "ask": ask, "p": float(prediction[k]), "e": float(expected[k]), "lag": lag_ms, "age": age_ms,
                      "act": action})
        self.stats["rows"] += len(ids)
        second = g // SECOND
        if second != self.last_second:
            self.last_second = second
            self.log({"k": "equity", "t": g, "cash": self.cash, "equity": self.equity_now,
                      "pos": {str(s): q.quantity for s, q in self.positions.items()},
                      "marks": {str(s): v for s, v in self.marks.items()}})

    def _decide(self, g: int, symbol: int, mid: float, bid: float, ask: float, spread_bps: float, expected: float,
                lag_ms: float, age_ms: float) -> str:
        s = self.strategy
        position = self.positions.setdefault(symbol, Position())
        if position.pending is not None:
            return "waiting"
        strong = not math.isnan(expected) and abs(expected) >= s.k * spread_bps + s.margin_bps
        direction = 1 if expected > 0 else -1
        if position.quantity == 0:
            if not strong:
                return ""
            if self.risk.halted:
                return "halted"
            if self.entries_until is not None and self.now >= self.entries_until:
                return "winding down"
            ticks = math.ceil(s.allowance_bps * mid / 1e4)
            price = int(ask) + ticks if direction > 0 else int(bid) - ticks
            refused = self._check(symbol, direction, s.size, price, mid, lag_ms, age_ms)
            if refused:
                return f"blocked: {refused}"
            position.exit_due = g + self.horizon
            self.stats["entries"] += 1
            self._send(symbol, direction, s.size, p.LIMIT, price, "enter", g, self.now, bid, ask, mid, expected)
            return "enter"
        held = _sign(position.quantity)
        loss_bps = (position.entry_price - mid) / position.entry_price * 1e4 * held
        if self.risk.halted:
            why = "flatten"
        elif loss_bps >= self.risk.limits.stop_loss_bps:
            why = "stop"
        elif position.exit_due is not None and g >= position.exit_due:
            if s.extend and strong and direction == held and not (self.entries_until and self.now >= self.entries_until):
                position.exit_due = g + self.horizon
                return "extend"
            why = "exit"
        else:
            return "holding"
        quantity = abs(position.quantity)
        if why == "flatten" or position.misses >= s.exit_tries:
            kind, price = p.MARKET, 0
        else:
            ticks = math.ceil(s.allowance_bps * mid / 1e4)
            kind, price = p.LIMIT, (int(bid) - ticks if held > 0 else int(ask) + ticks)
        refused = self._check(symbol, -held, quantity, price if kind == p.LIMIT else None, mid, lag_ms, age_ms)
        if refused:
            return f"blocked: {refused}"
        self._send(symbol, -held, quantity, kind, price, why, g, self.now, bid, ask, mid, expected)
        self.stats["exits"] += 1
        return why

    def _check(self, symbol: int, side: int, quantity: int, price: int | None, mid: float, lag_ms: float,
               age_ms: float) -> str | None:
        refused = self.risk.check(self.now, symbol, side, quantity, price, mid, self.exposure(), self.marks,
                                  self.in_flight, age_ms, lag_ms)
        if refused:
            self.stats["blocked"] += 1
        return refused

    def _send(self, symbol: int, side: int, quantity: int, kind: int, price: int, why: str, g: int, now: int,
              bid: float, ask: float, mid: float, expected: float) -> None:
        request = Request(self.next_id, symbol, side, kind, price, quantity, why, g, now, bid, ask, mid, expected)
        self.next_id += 1
        self.orders[request.id] = Order(request)
        self.positions.setdefault(symbol, Position()).pending = request.id
        event = {"k": "order", **asdict(request), "type": "market" if kind == p.MARKET else "limit"}
        del event["kind"]
        self.log(event)
        replies = self.sender(request)
        for wall, perf, message in replies or ():
            self.on_exchange(wall, perf, message)

    def _done(self, order: Order) -> None:
        if order.status == "done":
            return
        order.status = "done"
        request = order.request
        position = self.positions.setdefault(request.symbol, Position())
        if position.pending == request.id:
            position.pending = None
        if request.why != "enter" and order.filled < request.quantity:
            position.misses += 1
        if request.why == "enter" and position.quantity == 0:
            position.exit_due = None                   # nothing filled: nothing to exit
        del self.orders[request.id]

    def _halted(self, reason: str) -> None:
        self.log({"k": "risk", "t": self.now, "what": "halt", "detail": reason})
        self.flatten(self.now, reason)


class PaperBroker:
    """Fills on paper: an immediate-or-cancel order fills in full at the quote the trader saw when
    it decided (buying at the ask, selling at the bid) if its limit reaches that quote, and a market
    order always does. No latency, no queue, no partial fills, no market impact: the upper bound
    that live trading is measured against."""

    def __init__(self):
        self.trade_id = 0

    def __call__(self, request: Request) -> list:
        now = request.now
        out = [(now, now, p.Accepted(request.id, request.symbol, p.BUY if request.side > 0 else p.SELL,
                                     request.kind, request.price, request.quantity))]
        touch = request.ask if request.side > 0 else request.bid
        if math.isnan(touch):
            touch = request.mid                         # flattening without a quote: at the mid
        crosses = request.kind == p.MARKET or (request.price >= touch if request.side > 0 else request.price <= touch)
        if crosses and not math.isnan(touch):
            self.trade_id += 1
            out.append((now, now, p.Fill(request.id, request.symbol, self.trade_id,
                                         p.BUY if request.side > 0 else p.SELL, int(round(touch)), request.quantity, 1)))
        else:
            out.append((now, now, p.Cancelled(request.id, request.symbol, request.quantity, 1)))
        return out


def paper(frames, predictor, strategy: Strategy = Strategy(), limits: RiskLimits = RiskLimits(), grid_ms: int = 100,
          log: Callable[[dict], None] | None = None, warmup_s: float | None = None) -> Trader:
    """Runs the trader over recorded frames (``(t, connection, text)``, None where frames were lost,
    as :meth:`.LobStore.frames` yields them) with every order filled on paper. Whatever is still
    open at the end is closed at the last mid."""
    trader = Trader(predictor, strategy, limits, grid_ms, sender=PaperBroker(), log=log, warmup_s=warmup_s)
    last_connection = None
    for item in frames:
        if item is None:
            trader.on_gap(trader.now, "frames lost")
            continue
        t, connection, text = item
        if last_connection is not None and connection != last_connection:
            trader.on_gap(trader.now, "connection lost")        # live, it would have flattened when it dropped
        last_connection = connection
        trader.on_frame(t, connection, text)
    trader.flatten(trader.now, "end of the session")
    return trader


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)
