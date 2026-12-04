"""Runs a :class:`.Trader` against the exchange: market data from the WebSocket, orders over TCP.

The market data comes through Stage 5's :class:`.Recorder`, so a live run records its own session
in the recording format (``DATA/live/<session>/raw``), and everything the trader saw can be
replayed afterwards. The trader is a :class:`.Listener` of the recorder: it gets each frame the
moment it is recorded, and the recorder waits for a frame no longer than the next grid time, so a
grid step is never late because the feed was quiet.

Every event the trader logs goes, as a line of JSON, into ``DATA/live/<session>/trader``, a gzip
member per second like the market data (so a crash costs a second, and damage is detected).
Nothing here listens on a port: the run is a client of the exchange, and its dashboard is a file.

**The trading thread only trades.** Everything slow happens elsewhere: the market data and the
event log are compressed and written by writer threads (:class:`.BackgroundWriter`), and the
dashboard is drawn by a :class:`Painter` thread from a snapshot of the events. A smoke run with
all of that on the trading thread showed decisions up to 0.9 s late; :class:`Pauses` times what
can still stop the thread (garbage collection, its own work, waits that overran), and the run's
log keeps every pause, so the report can say where any late decision came from.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

from ..lob.features import SECOND
from ..lob.recorder import BackgroundWriter, Listener, WriterError
from . import protocol as p
from .session import Disconnected, OrderSession
from .trader import Request, Sent, Trader, Unsent

KEPT = ("equity", "order", "sent", "ack", "fill", "cancel", "reject", "unsent", "risk", "segment", "wind_down",
        "pause", "refresh")
SLOW_MS = 10.0                       # a callback, or a wait that overran, this long is logged as a pause


class EventLog:
    """Writes every event to disk and keeps the light ones in memory for the dashboard: every
    event but the grid rows, of which it keeps one per symbol per second."""

    def __init__(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        self.writer = BackgroundWriter(folder, rotate_seconds=600.0, flush_seconds=1.0, name="event-log")
        self.kept: dict[str, list] = {k: [] for k in (*KEPT, "row")}
        self.last_row: dict[int, int] = {}
        self.lines = 0
        self.failed: str | None = None    # the disk failed: the runner halts the trader (no record, no trading)

    def __call__(self, event: dict) -> None:
        if self.failed is None:
            try:
                self.writer.write(json.dumps(event, separators=(",", ":")) + "\n")
                self.lines += 1
            except WriterError as error:
                self.failed = str(error)
        kind = event["k"]
        if kind == "row":
            second = event["t"] // SECOND
            if self.last_row.get(event["s"]) != second:
                self.last_row[event["s"]] = second
                self.kept["row"].append({k: event[k] for k in ("t", "s", "mid", "bid", "ask", "p", "e", "lag", "act")})
        elif kind in self.kept:
            self.kept[kind].append(event)

    def close(self) -> None:
        try:
            self.writer.close()
        except WriterError as error:
            self.failed = self.failed or str(error)


@contextlib.contextmanager
def fine_timer():
    """Windows rounds every timed wait up to its timer tick (15.6 ms unless a program asks for
    less), so a trader waiting for its next grid step woke up about 5 ms late, and up to 15. This
    asks for 1 ms while the run lasts (Windows drops the request when the process ends anyway);
    elsewhere it does nothing."""
    winmm = None
    if sys.platform == "win32":
        try:
            winmm = ctypes.WinDLL("winmm")
            winmm.timeBeginPeriod(1)
        except OSError:
            winmm = None
    try:
        yield
    finally:
        if winmm is not None:
            winmm.timeEndPeriod(1)


class Pauses:
    """What stopped the trading thread, timed: every garbage collection that took a millisecond or
    more (it stops every thread), and whatever the runner reports. Collected on any thread; the
    trading thread takes them off with :meth:`drain` and logs them."""

    def __init__(self):
        self.found: deque = deque()
        self._started: int | None = None
        gc.callbacks.append(self._gc)

    def _gc(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._started = time.perf_counter_ns()
        elif self._started is not None:
            ms = (time.perf_counter_ns() - self._started) / 1e6
            self._started = None
            if ms >= 1.0:
                self.found.append((time.time_ns(), f"gc{info['generation']}", ms, threading.current_thread().name))

    def add(self, what: str, ms: float) -> None:
        self.found.append((time.time_ns(), what, ms, threading.current_thread().name))

    def drain(self) -> list:
        out = []
        while self.found:
            out.append(self.found.popleft())
        return out

    def close(self) -> None:
        if self._gc in gc.callbacks:
            gc.callbacks.remove(self._gc)


class Painter:
    """Draws the dashboard on its own thread: the trading thread hands it a snapshot of the events
    (copies of the lists, which costs microseconds; events are never changed once logged) and goes
    back to trading. A snapshot handed over while the last one is still being drawn is refused,
    so a slow disk or a long run can only make the page refresh less often."""

    def __init__(self, draw: Callable[[object], None]):
        self.draw = draw
        self.timings: deque = deque()     # (wall ns, ms, error or None), for the trading thread to log
        self.busy = False
        self._job = None
        self._closing = False
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._run, name="dashboard", daemon=True)
        self._thread.start()

    def submit(self, job) -> bool:
        if self.busy or self._closing:
            return False
        self.busy = True
        self._job = job
        self._wake.set()
        return True

    def close(self, timeout: float = 30.0) -> None:
        """Waits for the drawing in hand, then ends the thread."""
        self._closing = True
        self._wake.set()
        self._thread.join(timeout)

    def _run(self) -> None:
        while True:
            self._wake.wait()
            self._wake.clear()
            job, self._job = self._job, None
            if job is not None:
                wall, started = time.time_ns(), time.perf_counter_ns()
                error = None
                try:
                    self.draw(job)
                except Exception as failure:          # noqa: BLE001 - the trader matters more than its page
                    error = repr(failure)
                self.timings.append((wall, (time.perf_counter_ns() - started) / 1e6, error))
                self.busy = False
            if self._closing:
                return


class Runner(Listener):
    """Feeds the trader from the recorder and the order session, sends its orders, winds it down
    before the end, and prints a status line."""

    def __init__(self, trader: Trader, session: OrderSession, ends_at: float, wind_down_s: float,
                 status_every_s: float = 5.0, show: Callable[[str], None] = print,
                 refresh: Callable[[], None] | None = None, refresh_every_s: float = 5.0,
                 log: "EventLog | None" = None, pauses: Pauses | None = None, painter: Painter | None = None):
        self.trader, self.session = trader, session
        self.ends_at, self.wind_down_s = ends_at, wind_down_s
        self.status_every_s, self.show = status_every_s, show
        self.refresh, self.refresh_every_s = refresh, refresh_every_s
        self.log, self.pauses, self.painter = log, pauses, painter
        self.recorder = None
        self.stopped: str | None = None
        self._status_at = self._refresh_at = time.monotonic()
        self._due: int | None = None              # perf counter: when the recorder's wait should end
        trader.sender = self.send

    # ------------------------------------------------------------------ the recorder's listener

    def wait(self) -> float:
        grid = self.trader.feed.grid
        wait = 0.5 if grid is None else max(0.0, (grid - time.time_ns()) / 1e9 + 0.0005)  # just after the grid time
        self._due = time.perf_counter_ns() + int(wait * 1e9)
        return wait

    def on_frame(self, received_ns: int, connection: int, text: str) -> None:
        started = self._overran()
        self._replies()
        self.trader.on_frame(received_ns, connection, text)
        self._tick()
        self._took("frame", started)

    def on_idle(self) -> None:
        started = self._overran()
        self._replies()
        self.trader.on_clock(time.time_ns())
        self._tick()
        self._took("idle", started)

    def _overran(self) -> int:
        """A wait that ended well after it should have: the thread was held up outside the trader
        (by the operating system, the interpreter lock, or the market data library)."""
        now = time.perf_counter_ns()
        if self.pauses is not None and self._due is not None and (now - self._due) / 1e6 >= SLOW_MS:
            self.pauses.add("wait overran", (now - self._due) / 1e6)
        self._due = None
        return now

    def _took(self, what: str, started: int) -> None:
        ms = (time.perf_counter_ns() - started) / 1e6
        if self.pauses is not None and ms >= SLOW_MS:
            self.pauses.add(what, ms)

    def on_lost(self, why: str) -> None:
        self._replies()
        self.trader.on_gap(time.time_ns(), why)

    # ------------------------------------------------------------------ orders

    def send(self, request: Request) -> list:
        frame = p.encode_new_order(request.id, request.symbol, p.BUY if request.side > 0 else p.SELL, request.kind,
                                   p.IOC, request.price, request.quantity)
        try:
            wall, perf = self.session.send(frame)
        except (OSError, ConnectionError) as error:
            return [(time.time_ns(), time.perf_counter_ns(), Unsent(request.id, str(error)))]
        return [(wall, perf, Sent(request.id))]

    def _replies(self, replies: list | None = None) -> None:
        for wall, perf, message in self.session.poll() if replies is None else replies:
            if isinstance(message, Disconnected):
                self.trader.halt(wall, f"order connection lost: {message.why}")
                self.stop(f"order connection lost: {message.why}")
            else:
                self.trader.on_exchange(wall, perf, message)

    # ------------------------------------------------------------------ housekeeping

    def stop(self, why: str) -> None:
        if self.stopped is None:
            self.stopped = why
            if self.recorder is not None:
                self.recorder.stop()

    def _tick(self) -> None:
        trader, now = self.trader, time.monotonic()
        if now >= self.ends_at - self.wind_down_s:
            trader.wind_down(time.time_ns())
        failed = getattr(self.log, "failed", None)        # an EventLog's disk failed: no record, no trading
        if failed and not trader.risk.halted:
            trader.halt(time.time_ns(), f"event log failed: {failed}")
        if trader.risk.halted and trader.flat():
            self.stop(f"halted: {trader.risk.halted}")
        if now - self._status_at >= self.status_every_s:
            self._status_at = now
            self.show(self.status())
        if self.refresh is not None and now - self._refresh_at >= self.refresh_every_s:
            self._refresh_at = now
            self.refresh()
        self.housekeeping()

    def housekeeping(self) -> None:
        """Logs the pauses and dashboard drawings that other threads timed."""
        if self.log is None:
            return
        for wall, what, ms, thread in self.pauses.drain() if self.pauses is not None else ():
            self.log({"k": "pause", "t": wall, "what": what, "ms": round(ms, 3), "thread": thread})
        while self.painter is not None and self.painter.timings:
            wall, ms, error = self.painter.timings.popleft()
            self.log({"k": "refresh", "t": wall, "ms": round(ms, 3), "error": error})
            if error is not None:
                self.refresh = None
                self.log({"k": "message", "wall": wall, "what": f"dashboard switched off: {error}"})
                self.show(f"Dashboard switched off after an error: {error}")

    def status(self) -> str:
        trader = self.trader
        scale = 10 ** (trader.feed.decimals or 0)
        if trader.risk.halted:
            state = "HALTED"
        elif trader.feed.grid is None or trader.feed.warm_from is None or trader.now < trader.feed.warm_from:
            state = "warming up"
        elif trader.entries_until is not None:
            state = "winding down"
        else:
            state = "trading"
        positions = " ".join(f"{trader.feed.symbols.get(s, s)} {q.quantity:+d}" for s, q in sorted(trader.positions.items()))
        st = trader.stats
        return (f"{time.strftime('%H:%M:%S')}  {state:12} rows {st['rows']:>7}  entries {st['entries']:>4}  "
                f"fills {st['fills']:>5}  blocked {st['blocked']:>4}  {positions or 'flat'}  "
                f"P&L {trader.equity_now / scale:+.2f}")

    def finish(self, timeout_s: float = 10.0) -> None:
        """Ends the run: no entries, everything closed at market, replies waited for."""
        trader = self.trader
        trader.wind_down(time.time_ns())
        trader.flatten(time.time_ns(), "end of the run")
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not trader.flat() and self.session.connected:
            self._replies(self.session.wait(0.2))
            if trader.in_flight == 0 and not trader.flat():
                trader.flatten(time.time_ns(), "end of the run")
        self._replies()
        self.housekeeping()
