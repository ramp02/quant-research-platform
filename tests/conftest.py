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
