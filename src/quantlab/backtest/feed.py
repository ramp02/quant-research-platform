"""Market data for the backtester: the panel as session-by-symbol arrays.

Row ``i`` holds session ``i``'s as-traded bars and the splits and dividends going ex that day. The
broker's cost model also needs each stock's recent volatility and average dollar volume; those are
computed from the bars *before* each session, because at the open nobody knows the day's volume.
The arrays are read-only, so no component can change the market it trades in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.inputs import normalize_panel, prepare
from ..features.windows import lag, rolling_mean, rolling_std

FIELDS = ("open", "high", "low", "close", "volume")


class DataFeed:
    def __init__(self, panel: pd.DataFrame, window: int = 21):
        panel = normalize_panel(panel)
        if panel.empty:
            raise ValueError("the panel has no bars")
        self.sessions = pd.DatetimeIndex(np.sort(panel["date"].unique()))
        self.dates: list[pd.Timestamp] = list(self.sessions)      # fast lookups in the event loop
        self.symbols: list[str] = sorted(panel["symbol"].unique())
        self.names = np.array(self.symbols, dtype=object)
        self.column = {symbol: j for j, symbol in enumerate(self.symbols)}
        self.window = window
        wide = panel.set_index(["date", "symbol"])

        def grid(name: str) -> np.ndarray:
            return wide[name].unstack("symbol").reindex(index=self.sessions, columns=self.symbols).to_numpy(float)

        for name in FIELDS:
            setattr(self, name, grid(name))
        self.traded = np.isfinite(self.close)
        self.split = np.where(self.traded, np.nan_to_num(grid("split_ratio"), nan=1.0), 1.0)
        self.dividend = np.where(self.traded, np.nan_to_num(grid("dividend"), nan=0.0), 0.0)
        self.last_close = pd.DataFrame(self.close).ffill().to_numpy()     # marks for a symbol not trading
        self.split_days = (self.split != 1).any(axis=1)
        self.action_days = self.split_days | (self.dividend != 0).any(axis=1)
        self.sigma, self.adv = self._trailing(panel)
        self.frames = {symbol: frame.reset_index(drop=True) for symbol, frame in panel.groupby("symbol")}
        for name in (*FIELDS, "traded", "split", "dividend", "last_close", "split_days", "action_days",
                     "sigma", "adv"):
            getattr(self, name).flags.writeable = False

    def __len__(self) -> int:
        return len(self.sessions)

    def _trailing(self, panel: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Daily volatility of total returns and average dollar volume over each symbol's previous
        ``window`` bars, as known at each session's open."""
        sigma = np.full(self.close.shape, np.nan)
        adv = np.full(self.close.shape, np.nan)
        for symbol, frame in panel.groupby("symbol"):
            x = prepare(frame)
            rows = self.sessions.get_indexer(x.dates)
            j = self.column[symbol]
            sigma[rows, j] = lag(rolling_std(x.r_cc, self.window), 1)
            adv[rows, j] = lag(rolling_mean(x.dv, self.window), 1)
        return sigma, adv

    def history(self, field: str, session: int, bars: int) -> pd.DataFrame:
        """The last ``bars`` sessions of ``field`` up to and including ``session``."""
        if field not in (*FIELDS, "last_close"):
            raise ValueError(f"unknown field {field}")
        start = max(0, session - bars + 1)
        return pd.DataFrame(getattr(self, field)[start:session + 1], index=self.sessions[start:session + 1],
                            columns=self.symbols)

    def total_returns(self, symbol: str) -> pd.Series:
        """Close-to-close total returns of one symbol (a benchmark), by session date."""
        x = prepare(self.frames[symbol])
        return pd.Series(x.r_cc, index=x.dates, name=symbol)


class Signals:
    """Precomputed signals (features, or a model's predictions) as session-by-symbol arrays.

    ``frame`` is indexed by ``(date, symbol)``, as :meth:`FeatureSet.compute` returns it (or has
    those as columns), with one column per signal. A column is pivoted onto the feed's sessions the
    first time a strategy asks for it. The value at a session must only use data up to that
    session's close; Stage 2's truncation audit checks exactly that for the feature library.
    """

    def __init__(self, frame: pd.DataFrame, feed: DataFeed):
        if {"date", "symbol"} <= set(frame.columns):
            frame = frame.set_index(["date", "symbol"])
        if set(frame.index.names) != {"date", "symbol"}:
            raise ValueError("signals must be indexed by (date, symbol)")
        dates = pd.DatetimeIndex(frame.index.get_level_values("date")).as_unit("ns")
        symbols = frame.index.get_level_values("symbol")
        self.frame = frame.set_axis(pd.MultiIndex.from_arrays([dates, symbols], names=["date", "symbol"]))
        self.names = [str(c) for c in frame.columns]
        self.sessions = feed.sessions
        self.symbols = feed.symbols
        self._grids: dict[str, np.ndarray] = {}

    def matches(self, feed: DataFeed) -> bool:
        return self.sessions.equals(feed.sessions) and self.symbols == feed.symbols

    def grid(self, name: str) -> np.ndarray:
        """One signal for every session and symbol (NaN where it has no value)."""
        if name not in self._grids:
            if name not in self.frame.columns:
                raise KeyError(f"no signal named {name!r}; the signals are {', '.join(self.names)}")
            wide = self.frame[name].unstack("symbol").reindex(index=self.sessions, columns=self.symbols)
            grid = wide.to_numpy(dtype=float, copy=True)
            grid.flags.writeable = False
            self._grids[name] = grid
        return self._grids[name]

    def row(self, name: str, session: int) -> np.ndarray:
        return self.grid(name)[session]
