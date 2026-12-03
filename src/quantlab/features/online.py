"""Live features from a short buffer per symbol, identical to the research values.

A live system gets one bar per symbol per session and needs that session's features before the next
open. Recomputing from the full history every day would work but wastes time, and a separate
"fast" implementation for live use would sooner or later drift from the code the model was trained
on. This engine keeps only ``feature_set.lookback`` bars per symbol and runs the same
:meth:`~quantlab.features.registry.FeatureSet.compute` on them. Every feature reads exactly its
declared lookback, so the live values are bit-identical to the batch ones, which the tests check
session by session.

The benchmark's bars are kept back to the oldest bar any symbol buffer still holds, because
market-relative features need the benchmark's return over each of those bars.
"""

from __future__ import annotations

from collections import deque

import pandas as pd

from .inputs import PANEL_COLUMNS, normalize_panel
from .registry import FeatureSet


class OnlineFeatureEngine:
    def __init__(self, feature_set: FeatureSet, benchmark: str | None = "SPY",
                 universe: list[str] | None = None):
        self.feature_set = feature_set
        self.benchmark = benchmark
        self.universe = None if universe is None else list(universe)
        self.size = feature_set.lookback
        self._bars: dict[str, deque] = {}
        self._market: deque = deque()
        self.last_date: pd.Timestamp | None = None

    @property
    def symbols(self) -> list[str]:
        return sorted(self._bars)

    def buffered(self) -> int:
        """Bars held in memory across every buffer."""
        return sum(len(b) for b in self._bars.values()) + len(self._market)

    def seed(self, panel: pd.DataFrame) -> "OnlineFeatureEngine":
        """Load past sessions (from the store, at start-up) without computing anything."""
        for _, bars in normalize_panel(panel).groupby("date", sort=True):
            self._add(bars)
        return self

    def update(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Add one session's bars (panel columns, one date) and return that session's features."""
        bars = normalize_panel(bars)
        if bars["date"].nunique() != 1:
            raise ValueError("update() takes the bars of exactly one session")
        self._add(bars)
        return self.current()

    def current(self) -> pd.DataFrame:
        """Features for the latest session, indexed by ``(date, symbol)``."""
        if self.last_date is None:
            raise ValueError("no bars yet")
        today = {s for s, buf in self._bars.items() if buf[-1][0] == self.last_date}
        if self._market and self._market[-1][0] == self.last_date:
            today.add(self.benchmark)
        candidates = self.universe if self.universe is not None else self.symbols
        universe = [s for s in candidates if s in today]
        features = self.feature_set.compute(self.panel(), benchmark=self.benchmark, universe=universe)
        return features[features.index.get_level_values("date") == self.last_date]

    def panel(self) -> pd.DataFrame:
        rows = [(symbol, *bar) for symbol, buf in self._bars.items() for bar in buf]
        rows += [(self.benchmark, *bar) for bar in self._market]
        return normalize_panel(pd.DataFrame(rows, columns=PANEL_COLUMNS))

    # ------------------------------------------------------------------ internals

    def _add(self, bars: pd.DataFrame) -> None:
        date = bars["date"].iloc[0]
        if self.last_date is not None and date <= self.last_date:
            raise ValueError(f"bars for {date.date()} arrived after {self.last_date.date()}: sessions must be in order")
        if bars["symbol"].duplicated().any():
            raise ValueError("one bar per symbol per session")
        for row in bars.itertuples(index=False):
            bar = (row.date, row.open, row.high, row.low, row.close, row.volume, row.split_ratio, row.dividend)
            if row.symbol == self.benchmark:
                self._market.append(bar)
            else:
                self._bars.setdefault(row.symbol, deque(maxlen=self.size)).append(bar)
        self.last_date = date
        self._prune_market()

    def _prune_market(self) -> None:
        if not self._bars:
            oldest = self.last_date
        else:
            oldest = min(buf[0][0] for buf in self._bars.values())
        while len(self._market) > self.size and self._market[0][0] < oldest:
            self._market.popleft()
