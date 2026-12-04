"""Synthetic order-book markets, written exactly as the recorder writes the exchange's feed.

They test the research pipeline against a known truth:

* :func:`noise_market`: the mid is a pure random walk and everything else in the feed (spread,
  depth, trades) is drawn at random, independently of what comes next. Nothing can predict the
  mid's next move, so any feature or model that scores well here has a leak.
* :func:`zero_intelligence_market`: orders arrive, cancel and execute at random, with no
  information behind them (Smith, Farmer, Gillemot and Krishnamurthy 2003). The book's own
  mechanics still make the next move partly predictable: a thin bid queue is eaten through sooner
  than a thick ask queue, so the imbalance at the best quotes predicts the next mid change. A
  pipeline that cannot find that is broken.

:func:`write_session` stores either in the recorder's layout (one connection, one raw file), so
parsing, quality checks, features and models all run on them unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np

from .recorder import RawWriter, SessionInfo

NAMES = ["ALPHA", "BETA", "GAMMA"]
PRICES = [10_000, 4_250, 25_000]              # starting mids in ticks, as on the exchange
FRAME_NS = 50_000_000                         # the exchange publishes a frame every 50 ms
START_NS = 1_767_225_600_000_000_000          # 2026-01-01 00:00 UTC
DEPTH = 10

Frame = tuple[int, str]                       # (receive time ns, frame text)


def _dumps(messages: list) -> str:
    return json.dumps(messages, separators=(",", ":"))


def _snapshot(books: list[tuple[list, list]]) -> str:
    messages: list = [{"type": "symbols", "decimals": 2,
                       "symbols": [{"id": i, "name": NAMES[i]} for i in range(len(books))]}]
    for i, (bids, asks) in enumerate(books):
        messages.append({"type": "book", "symbol": i, "bids": bids, "asks": asks})
    return _dumps(messages)


class _Clock:
    """Receive times: one frame every 50 ms, each arriving a little after it was published."""

    def __init__(self, rng: np.random.Generator):
        self.rng, self.k = rng, 0

    def frame(self) -> tuple[int, int]:
        """(publish time ms, receive time ns) of the next frame."""
        published = START_NS + self.k * FRAME_NS
        self.k += 1
        return published // 1_000_000, published + int(self.rng.integers(200_000, 2_000_000))


def _trades(rng, ids: list, symbol: int, fills: list[tuple[int, int, int]], published_ms: int) -> dict:
    """A trades message for fills ``(side, price, qty)`` in the order they happened (newest first
    on the wire, as the exchange sends them)."""
    times = np.sort(published_ms - rng.integers(0, 50, len(fills)))
    out = []
    for (side, price, qty), t in zip(fills, times):
        ids[symbol] += 1
        out.append({"id": ids[symbol], "time": int(t), "side": "BUY" if side > 0 else "SELL",
                    "price": int(price), "qty": int(qty)})
    return {"type": "trades", "symbol": symbol, "trades": out[::-1]}


def noise_market(minutes: float, seed: int = 0, symbols: int = 3, move: float = 0.2,
                 trade_rate: float = 1.0) -> Iterator[Frame]:
    """A market with nothing to predict. In each frame each mid moves by one or two half ticks with
    probability ``move`` (a random walk with independent steps); the spread, the depth and
    ``trade_rate`` trades on average are redrawn at random, whatever happened before."""
    rng = np.random.default_rng(seed)
    clock = _Clock(rng)
    n = int(minutes * 60e9 / FRAME_NS)
    # everything drawn up front; mids in half ticks, so a mid between two ticks is exact
    steps = np.where(rng.random((n, symbols)) < move, rng.choice([-2, -1, 1, 2], (n, symbols)), 0)
    mids = 2 * np.asarray(PRICES[:symbols]) + np.vstack([np.zeros((1, symbols), dtype=np.int64),
                                                         np.cumsum(steps, axis=0)])
    widths = 2 * rng.integers(0, 3, (n + 1, symbols)) + 2 - (mids & 1)    # same parity as the mid: 1 to 6 ticks
    gaps = rng.integers(1, 4, (n + 1, symbols, 2, DEPTH))
    offsets = np.cumsum(gaps, axis=3) - gaps                               # 0, then the gaps added up
    quantities = rng.integers(1, 200, (n + 1, symbols, 2, DEPTH))
    counts = rng.poisson(trade_rate, (n + 1, symbols))
    ids = [0] * symbols

    def book(k: int, s: int) -> tuple[list, list]:
        bid, ask = (mids[k, s] - widths[k, s]) // 2, (mids[k, s] + widths[k, s]) // 2
        return (np.column_stack([bid - offsets[k, s, 0], quantities[k, s, 0]]).tolist(),
                np.column_stack([ask + offsets[k, s, 1], quantities[k, s, 1]]).tolist())

    yield clock.frame()[1], _snapshot([book(0, s) for s in range(symbols)])
    for k in range(1, n + 1):
        published, received = clock.frame()
        messages = []
        for s in range(symbols):
            bids, asks = book(k, s)
            messages.append({"type": "book", "symbol": s, "bids": bids, "asks": asks})
            if counts[k, s]:
                sides = rng.choice([1, -1], counts[k, s])
                fills = [(int(side), asks[0][0] if side > 0 else bids[0][0], int(q))
                         for side, q in zip(sides, rng.integers(1, 50, counts[k, s]))]
                messages.append(_trades(rng, ids, s, fills, published))
        yield received, _dumps(messages)


class _Book:
    """One symbol's book in a zero-intelligence market: price level -> resting quantity."""

    def __init__(self, rng: np.random.Generator, mid: int, width: int):
        self.rng, self.width = rng, width
        self.bids = {mid - k: int(rng.integers(5, 40)) for k in range(1, width + 1)}
        self.asks = {mid + k: int(rng.integers(5, 40)) for k in range(1, width + 1)}

    def limit(self, side: int, quantity: int) -> None:
        # anywhere from just inside the opposite best to ``width`` ticks behind it; never crossing
        if side > 0:
            price = min(self.asks) - int(self.rng.integers(1, self.width + 1))
            self.bids[price] = self.bids.get(price, 0) + quantity
        else:
            price = max(self.bids) + int(self.rng.integers(1, self.width + 1))
            self.asks[price] = self.asks.get(price, 0) + quantity

    def market(self, side: int, quantity: int, fills: list) -> None:
        book = self.asks if side > 0 else self.bids
        while quantity > 0 and book:
            price = min(book) if side > 0 else max(book)
            take = min(quantity, book[price])
            fills.append((side, price, take))
            quantity -= take
            if take == book[price]:
                del book[price]
            else:
                book[price] -= take
        self._refill()

    def cancel(self, rate: float) -> None:
        for book in (self.bids, self.asks):
            prices = list(book)
            left = np.fromiter(book.values(), dtype=np.int64, count=len(prices))
            left -= self.rng.binomial(left, rate)
            for price, quantity in zip(prices, left):
                if quantity > 0:
                    book[price] = int(quantity)
                else:
                    del book[price]
        self._refill()

    def _refill(self) -> None:
        # a side eaten away entirely: a new order arrives at the far end of the range
        if not self.asks:
            self.asks[max(self.bids) + self.width] = int(self.rng.integers(5, 40))
        if not self.bids:
            self.bids[min(self.asks) - self.width] = int(self.rng.integers(5, 40))

    def levels(self) -> tuple[list, list]:
        bids = sorted(self.bids.items(), reverse=True)[:DEPTH]
        asks = sorted(self.asks.items())[:DEPTH]
        return [[int(p), int(q)] for p, q in bids], [[int(p), int(q)] for p, q in asks]


def zero_intelligence_market(minutes: float, seed: int = 0, symbols: int = 3, limit_rate: float = 1.5,
                             market_rate: float = 0.5, cancel_rate: float = 0.05,
                             width: int = 8) -> Iterator[Frame]:
    """Random order flow, per frame and per side: ``limit_rate`` limit orders on average, each up to
    ``width`` ticks behind the opposite best; ``market_rate`` market orders; and every resting
    share cancelled with probability ``cancel_rate``."""
    rng = np.random.default_rng(seed)
    clock = _Clock(rng)
    books = [_Book(rng, PRICES[s], width) for s in range(symbols)]
    ids = [0] * symbols
    yield clock.frame()[1], _snapshot([b.levels() for b in books])
    for _ in range(int(minutes * 60e9 / FRAME_NS)):
        published, received = clock.frame()
        messages = []
        for s, b in enumerate(books):
            arrivals = rng.poisson([limit_rate, limit_rate, market_rate, market_rate])
            events = ([("limit", 1)] * arrivals[0] + [("limit", -1)] * arrivals[1]
                      + [("market", 1)] * arrivals[2] + [("market", -1)] * arrivals[3])
            fills: list = []
            for i in rng.permutation(len(events)):
                kind, side = events[i]
                if kind == "limit":
                    b.limit(side, int(rng.integers(1, 40)))
                else:
                    b.market(side, int(rng.integers(1, 30)), fills)
            b.cancel(cancel_rate)                           # some share is cancelled in almost every frame,
            bids, asks = b.levels()                         # so every frame carries every book
            messages.append({"type": "book", "symbol": s, "bids": bids, "asks": asks})
            if fills:
                messages.append(_trades(rng, ids, s, fills, published))
        yield received, _dumps(messages)


MARKETS = {"noise": noise_market, "zi": zero_intelligence_market}


def write_session(root: str | Path, name: str, frames: Iterator[Frame], url: str = "synthetic") -> SessionInfo:
    """Stores frames as one recorded session (one connection) under ``root/name``."""
    folder = Path(root) / name
    (folder / "raw").mkdir(parents=True, exist_ok=False)
    info = SessionInfo(session=name, url=url, started_ns=0, connections=1)
    writer = RawWriter(folder / "raw", rotate_seconds=float("inf"), flush_seconds=1.0)
    last = 0
    for received, text in frames:
        if info.frames == 0:
            info.started_ns = received - 1_000_000
        writer.write(f"{received} 1 {text}\n", now=received / 1e9)     # a member per simulated second
        info.frames += 1
        info.bytes += len(text)
        last = received
    writer.close()
    info.ended_ns, info.files, info.members = last, writer.files, writer.members
    info.save(folder)
    return info


def simulate(root: str | Path, kind: str, minutes: float, seed: int = 0, symbols: int = 3,
             name: str | None = None) -> SessionInfo:
    """Writes a synthetic session (``kind`` "noise" or "zi"), named ``sim-<kind>-<seed>`` by default."""
    if kind not in MARKETS:
        raise ValueError(f"unknown market {kind!r}: choose from {', '.join(MARKETS)}")
    if not 1 <= symbols <= len(NAMES):
        raise ValueError(f"between 1 and {len(NAMES)} symbols")
    return write_session(root, name or f"sim-{kind}-{seed}", MARKETS[kind](minutes, seed=seed, symbols=symbols),
                         url=f"synthetic:{kind}")
