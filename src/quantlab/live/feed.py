"""Order-book features for a live trader, one frame at a time, exactly as research computes them.

Research reads a recording in two passes: :func:`.lob.store.parse` turns the frames into books and
trades, and :func:`.lob.features.replay` feeds them through the :class:`.FeatureEngine`. A trader
cannot wait for the end of the session, so :class:`LiveFeatures` does both for each frame as it
arrives, with the same pieces: frames read by :func:`.lob.store.read_frame`, the same segment rule
(a new connection, or anything unreadable, starts one), trades sent twice kept once, each frame's
books applied before its trades, trades summed per symbol in ID order, the same engine, and the
same 30-second warm-up after every segment starts.

The one thing live has that a recording does not is a clock. A grid time ``g`` is sampled once the
trader knows no more frames can arrive at or before it: when a frame stamped after ``g`` arrives
(sampled before that frame is applied, as replay does), or when the clock has passed ``g`` with no
frame (the next frame will be stamped later still). Either way the row at ``g`` holds exactly the
frames received by ``g``, which is what replay computes from the recording. The tests check that
the two agree to the last bit.
"""

from __future__ import annotations

from collections import Counter
from typing import Callable

import numpy as np

from ..lob.features import SECOND, WARMUP_S, FeatureEngine
from ..lob.store import DEPTH, UNREADABLE, read_frame

#: Called with a grid time and ``[(symbol, values), ...]``: each symbol's features (then mid, bid
#: and ask), for the symbols with a two-sided book.
OnGrid = Callable[[int, list], None]


class LiveFeatures:
    def __init__(self, grid_ms: int = 100, warmup_s: float = WARMUP_S):
        self.step = grid_ms * 1_000_000
        self.warmup = int(warmup_s * SECOND)
        self.engine = FeatureEngine([])
        self.symbols: dict[int, str] = {}
        self.decimals: int | None = None
        self.segment = 0
        self.last_connection: int | None = None
        self.lost = False
        self.grid: int | None = None             # the next grid time to sample; None until warm-up is set
        self.warm_from: int | None = None
        self.last_frame_ns: int | None = None
        self.seen: set[tuple[int, int]] = set()  # trades already applied, by (symbol, id)
        self.counts: Counter = Counter()

    # ------------------------------------------------------------------ inputs

    def on_frame(self, t: int, connection: int, text: str, on_grid: OnGrid) -> str | None:
        """One frame, received at ``t``. Samples the grid times before ``t``, then applies it.
        Returns ``"new"`` when the frame started a segment, ``"lost"`` when it could not be read."""
        try:
            frame = read_frame(text)
        except UNREADABLE:
            self.counts["frames_unreadable"] += 1
            self.on_gap()
            return "lost"
        here = self.segment + (self.lost or connection != self.last_connection)
        started = here != self.segment
        if started:
            for symbol in frame.symbols:
                self.engine.add(symbol)
            self.engine.reset(t)
            self.segment = here
            self.warm_from = t + self.warmup
            self.grid = -(-self.warm_from // self.step) * self.step
        else:
            self.sample_before(t, on_grid)
        self._apply(t, frame)
        self.last_connection, self.lost, self.last_frame_ns = connection, False, t
        self.counts["frames"] += 1
        return "new" if started else None

    def on_clock(self, now: int, on_grid: OnGrid) -> None:
        """No frame for a while: every grid time before ``now`` can be sampled."""
        self.sample_before(now, on_grid)

    def on_gap(self) -> None:
        """Frames were lost (or the connection dropped): stop sampling until a new segment starts."""
        if not self.lost:
            self.counts["holes"] += 1
        self.lost = True
        self.grid = None

    # ------------------------------------------------------------------ the engine

    def sample_before(self, t: int, on_grid: OnGrid) -> None:
        if self.grid is None:
            return
        engine = self.engine
        while self.grid < t:
            g = self.grid
            rows = []
            for symbol in engine.symbols:
                values = engine.sample(symbol, g)
                if values is not None:
                    rows.append((symbol, values))
            self.grid = g + self.step
            on_grid(g, rows)

    def _apply(self, t: int, frame) -> None:
        engine = self.engine
        self.symbols.update(frame.symbols)
        if self.decimals is None and frame.decimals is not None:
            self.decimals = int(frame.decimals)
        for symbol, bid_levels, ask_levels, row in frame.books:
            engine.add(symbol)
            engine.on_book(symbol, t, row[0:DEPTH], row[DEPTH:2 * DEPTH], row[2 * DEPTH:3 * DEPTH], row[3 * DEPTH:],
                           bid_levels, ask_levels)
        fresh: dict[int, list] = {}
        for symbol, trade_id, _, side, price, quantity in frame.trades:
            key = (symbol, trade_id)
            if key in self.seen:
                self.counts["trades_repeated"] += 1
                continue
            self.seen.add(key)
            fresh.setdefault(symbol, []).append((trade_id, side, price, quantity))
        for symbol in sorted(fresh):
            batch = sorted(fresh[symbol])
            engine.add(symbol)
            engine.on_trades(symbol, t, sum(s * q for _, s, _, q in batch), sum(q for *_, q in batch), len(batch),
                             sum(p * q for _, _, p, q in batch), batch[-1][2])
        self.counts["trades"] += sum(len(b) for b in fresh.values())


def as_rows(rows: list) -> tuple[list[int], np.ndarray]:
    """The symbols and their values as a 2-D array, from what :data:`OnGrid` receives."""
    return [s for s, _ in rows], np.array([v for _, v in rows], dtype=float).reshape(len(rows), -1)
