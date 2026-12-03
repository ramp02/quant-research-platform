from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlab.data import adjust
from quantlab.data.schema import DIVIDEND, SPLIT, SymbolData
from quantlab.data.sources import SyntheticSource
from quantlab.data.store import ParquetStore


@pytest.fixture
def source() -> SyntheticSource:
    return SyntheticSource(seed=11)


@pytest.fixture
def store(tmp_path) -> ParquetStore:
    return ParquetStore(tmp_path / "store")


def ts(day: str, hour: int = 12) -> pd.Timestamp:
    """An ingest time: a UTC timestamp on the given day."""
    return pd.Timestamp(day).tz_localize("UTC") + pd.Timedelta(hours=hour)


def bars_frame(rows: list[tuple]) -> pd.DataFrame:
    """rows of (date, open, high, low, close, volume)."""
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"])
    df["volume"] = df["volume"].astype("int64")
    return df


def actions_frame(rows: list[tuple]) -> pd.DataFrame:
    """rows of (date, kind, value)."""
    df = pd.DataFrame(rows, columns=["date", "kind", "value"])
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = df["value"].astype(float)
    return df


def symbol_data(symbol: str, bars: pd.DataFrame, actions: pd.DataFrame | None = None,
                start: str | None = None, end: str | None = None) -> SymbolData:
    actions = actions if actions is not None else actions_frame([])
    start_ts = pd.Timestamp(start) if start else bars["date"].min()
    end_ts = pd.Timestamp(end) if end else bars["date"].max()
    return SymbolData(symbol, start_ts, end_ts, bars, actions)


def yahoo_view(bars: pd.DataFrame, actions: pd.DataFrame, tz: str = "America/New_York"):
    """What yfinance would return for as-traded ``bars``/``actions``: prices, volumes and
    dividends adjusted for every split (``auto_adjust=False``), Adj Close adjusted for dividends
    too, time-zone-aware indexes, and the action series at 09:30 local time."""
    s = adjust.split_factor(bars["date"], actions)
    f = adjust.total_return_factor(bars, actions)
    index = pd.DatetimeIndex(bars["date"]).tz_localize(tz)
    history = pd.DataFrame({
        "Open": bars["open"].to_numpy() / s, "High": bars["high"].to_numpy() / s,
        "Low": bars["low"].to_numpy() / s, "Close": bars["close"].to_numpy() / s,
        "Adj Close": bars["close"].to_numpy() * f * 1.0,
        "Volume": bars["volume"].to_numpy() * s,
    }, index=index)
    splits = actions[actions["kind"] == SPLIT]
    dividends = actions[actions["kind"] == DIVIDEND]
    at_open = pd.Timedelta(hours=9, minutes=30)
    split_series = pd.Series(splits["value"].to_numpy(),
                             index=pd.DatetimeIndex(splits["date"] + at_open).tz_localize(tz))
    div_s = adjust.split_factor(dividends["date"], actions)
    dividend_series = pd.Series(dividends["value"].to_numpy() / div_s,
                                index=pd.DatetimeIndex(dividends["date"] + at_open).tz_localize(tz))
    return history, split_series, dividend_series


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


# ------------------------------------------------------------------ Stage 2: panels


PANEL_SYMBOLS = ["AAA", "BBB", "CCC", "DDD", "SPY"]


@pytest.fixture(scope="session")
def synthetic_panel(tmp_path_factory) -> pd.DataFrame:
    """Four stocks and SPY over ten years, through the store and catalog like real data. A low
    split threshold gives every stock several splits; dividends go ex every quarter."""
    from quantlab.data.catalog import Catalog
    from quantlab.features import load_panel

    root = tmp_path_factory.mktemp("panel")
    store = ParquetStore(root)
    source = SyntheticSource(seed=5, split_above=120)
    for symbol in PANEL_SYMBOLS:
        store.ingest(source.fetch(symbol, "2000-01-01", "2009-12-31"), source="synthetic")
    with Catalog(root) as cat:
        return load_panel(cat)


@pytest.fixture(scope="session")
def synthetic_features(synthetic_panel) -> pd.DataFrame:
    from quantlab.features import default_features

    return default_features().compute(synthetic_panel, benchmark="SPY")


def panel_frame(rows: list[tuple], symbol: str = "X", start: str = "2024-01-01") -> pd.DataFrame:
    """A one-symbol panel on consecutive weekdays from rows of
    (open, high, low, close, volume, split_ratio, dividend)."""
    from quantlab.features.inputs import normalize_panel

    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume", "split_ratio", "dividend"])
    df.insert(0, "date", pd.bdate_range(start, periods=len(rows)))
    df.insert(0, "symbol", symbol)
    return normalize_panel(df)


def closes_panel(closes, symbol: str = "X", start: str = "2024-01-01", volume: float = 1e6) -> pd.DataFrame:
    """A panel where every bar opens, trades and closes at one price, with no corporate actions."""
    return panel_frame([(c, c, c, c, volume, 1.0, 0.0) for c in closes], symbol, start)


def gbm_panel(symbols: int, days: int, seed: int, benchmark: str = "SPY") -> pd.DataFrame:
    """Independent driftless random walks with overnight and intraday moves. Nothing observable at
    any close says anything about later returns, so no honest feature can predict them."""
    from quantlab.features.inputs import normalize_panel

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2001-01-01", periods=days)
    frames = []
    for name in [f"S{i:02d}" for i in range(symbols)] + [benchmark]:
        vol = rng.uniform(0.15, 0.6) / np.sqrt(252)
        steps = np.empty(2 * days)
        steps[0::2] = rng.standard_normal(days) * vol * 0.5     # overnight
        steps[1::2] = rng.standard_normal(days) * vol * 0.85    # open to close
        path = np.log(rng.uniform(20, 200)) + np.cumsum(steps)
        opens, closes = np.exp(path[0::2]), np.exp(path[1::2])
        wick = np.abs(rng.standard_normal((2, days))) * vol * 0.3
        frames.append(pd.DataFrame({
            "symbol": name, "date": dates, "open": opens, "close": closes,
            "high": np.maximum(opens, closes) * np.exp(wick[0]), "low": np.minimum(opens, closes) * np.exp(-wick[1]),
            "volume": rng.lognormal(13, 0.5, days).round(), "split_ratio": 1.0, "dividend": 0.0,
        }))
    return normalize_panel(pd.concat(frames, ignore_index=True))
