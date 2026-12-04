"""Risk controls, checked by the trader before every order and on every grid step.

The exchange has its own checks (order size, notional, a price collar, a position limit), but they
protect the exchange from a client, not the client from itself: they are wide, and a rejected order
says nothing about a strategy losing money. These limits are the trader's own, tighter, and they
can stop the trader altogether.

Two kinds of check:

* **Before an order** (:meth:`RiskManager.check`): size, position and gross exposure after the
  order (counting orders still in flight as if they fill), the limit price against the mid, the
  order rate and the number of orders in flight, and whether the market data is fresh. An order
  that only reduces a position skips the position, exposure, freshness and halt checks: getting out
  must never be blocked by a limit meant to stop getting in.
* **All the time** (:meth:`RiskManager.on_equity`, :meth:`RiskManager.on_reject`): a drawdown
  from the peak, a total loss, or too many rejects in a window **halt** the trader. Halted, it
  sends no new entries, flattens every position with market orders, and stays halted: a person has
  to look before it trades again.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RiskLimits:
    max_order_qty: int = 50                 # shares in one order
    max_position: int = 30                  # shares per symbol, long or short
    max_gross_notional: int = 2_000_000     # ticks x shares over every symbol, positions plus orders in flight
    collar_bps: float = 50.0                # a limit price at most this far from the mid
    orders_per_second: float = 10.0         # a token bucket: this rate on average...
    burst: int = 20                         # ...and at most this many at once
    max_in_flight: int = 6                  # orders sent and not yet finished
    stale_ms: float = 250.0                 # no entries when the last market data frame is older than this
    max_lag_ms: float = 100.0               # no entries decided this long after their grid time
    stop_loss_bps: float = 25.0             # exit a position that has lost this much against its entry
    max_drawdown: int = 100_000             # ticks x shares below the peak of equity: halt
    max_loss: int = 100_000                 # ticks x shares below the starting equity: halt
    max_rejects: int = 5                    # rejected orders within reject_window_s: halt
    reject_window_s: float = 60.0

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Exposure:
    """What one symbol holds and has in flight, for the checks."""

    position: int = 0
    buying: int = 0             # shares in buy orders in flight
    selling: int = 0            # shares in sell orders in flight


class RiskManager:
    """Applies :class:`RiskLimits`. Every check returns a reason when it refuses, or None."""

    def __init__(self, limits: RiskLimits):
        self.limits = limits
        self.halted: str | None = None          # why, once halted
        self.halted_at: int | None = None
        self.peak: float | None = None
        self.start: float | None = None
        self.tokens = float(limits.burst)
        self.refilled: int | None = None
        self.rejects: deque = deque()

    # ------------------------------------------------------------------ before an order

    def check(self, now: int, symbol: int, side: int, quantity: int, price: int | None, mid: float,
              exposure: dict[int, Exposure], marks: dict[int, float], in_flight: int, data_age_ms: float,
              lag_ms: float) -> str | None:
        """Whether an order may go: ``side`` +1 buys, -1 sells; ``price`` None for a market order."""
        limits = self.limits
        here = exposure.get(symbol, Exposure())
        reduces = here.position != 0 and side == -_sign(here.position) and quantity <= abs(here.position)
        if quantity <= 0 or quantity > limits.max_order_qty:
            return "order size"
        if price is not None and abs(price - mid) * 1e4 > limits.collar_bps * mid:
            return "price collar"
        if not reduces:
            if self.halted:
                return "halted"
            if data_age_ms > limits.stale_ms:
                return "stale market data"
            if lag_ms > limits.max_lag_ms:
                return "late decision"
            worst = here.position + here.buying + quantity if side > 0 else here.position - here.selling - quantity
            if abs(worst) > limits.max_position:
                return "position limit"
            if self.gross(exposure, marks, symbol, side * quantity) > limits.max_gross_notional:
                return "gross exposure"
        if in_flight >= limits.max_in_flight:
            return "orders in flight"
        if not self._take_token(now):
            return "order rate"
        return None

    @staticmethod
    def gross(exposure: dict[int, Exposure], marks: dict[int, float], symbol: int | None = None,
              extra: int = 0) -> float:
        """Gross exposure at the marks, every order in flight counted as filled (the worse way),
        with ``extra`` shares more in ``symbol``."""
        total = 0.0
        for s, e in exposure.items():
            more = extra if s == symbol else 0
            worst = max(abs(e.position + e.buying + max(more, 0)), abs(e.position - e.selling + min(more, 0)))
            total += worst * marks.get(s, 0.0)
        if symbol is not None and symbol not in exposure:
            total += abs(extra) * marks.get(symbol, 0.0)
        return total

    def _take_token(self, now: int) -> bool:
        limits = self.limits
        if self.refilled is not None:
            self.tokens = min(float(limits.burst), self.tokens + (now - self.refilled) / 1e9 * limits.orders_per_second)
        self.refilled = now
        if self.tokens < 1.0:
            return False
        self.tokens -= 1.0
        return True

    # ------------------------------------------------------------------ all the time

    def on_equity(self, now: int, equity: float) -> str | None:
        """Tracks equity (cash plus positions at the mid); halts on a drawdown or a loss."""
        if self.start is None:
            self.start = self.peak = equity
        self.peak = max(self.peak, equity)
        if self.peak - equity > self.limits.max_drawdown:
            return self.halt(now, f"drawdown {self.peak - equity:.0f} over {self.limits.max_drawdown}")
        if self.start - equity > self.limits.max_loss:
            return self.halt(now, f"loss {self.start - equity:.0f} over {self.limits.max_loss}")
        return None

    def on_reject(self, now: int) -> str | None:
        self.rejects.append(now)
        while self.rejects and self.rejects[0] <= now - self.limits.reject_window_s * 1e9:
            self.rejects.popleft()
        if len(self.rejects) > self.limits.max_rejects:
            return self.halt(now, f"{len(self.rejects)} rejects within {self.limits.reject_window_s:g} s")
        return None

    def halt(self, now: int, reason: str) -> str | None:
        """Stops all new entries for good. Returns the reason the first time only."""
        if self.halted:
            return None
        self.halted, self.halted_at = reason, now
        return reason


def _sign(x: int) -> int:
    return (x > 0) - (x < 0)
