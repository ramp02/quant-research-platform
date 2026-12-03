"""Canonical schemas for everything the store holds.

All prices are **as traded**: what the tape showed on that day, before any split or dividend
adjustment. Adjusted prices are always derived at query time from the corporate actions, never
stored, so a new split or dividend can never leave stale adjusted numbers behind.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import pyarrow as pa

SPLIT = "split"
DIVIDEND = "dividend"

#: One row per symbol per trading day (``symbol`` lives in the partition path, not the file).
BAR_COLUMNS = ["date", "open", "high", "low", "close", "volume", "deleted", "ingested_at"]
BARS_SCHEMA = pa.schema([
    ("date", pa.date32()),
    ("open", pa.float64()),
    ("high", pa.float64()),
    ("low", pa.float64()),
    ("close", pa.float64()),
    ("volume", pa.int64()),
    ("deleted", pa.bool_()),          # tombstone: the source no longer reports this bar
    ("ingested_at", pa.timestamp("us", tz="UTC")),
])

#: Corporate actions. ``value`` is the split ratio (new shares per old share, so 4.0 for 4-for-1)
#: or the cash dividend per as-traded share. ``date`` is the ex-date.
ACTION_COLUMNS = ["date", "kind", "value", "deleted", "ingested_at"]
ACTIONS_SCHEMA = pa.schema([
    ("date", pa.date32()),
    ("kind", pa.string()),
    ("value", pa.float64()),
    ("deleted", pa.bool_()),
    ("ingested_at", pa.timestamp("us", tz="UTC")),
])

#: The value columns that make two versions of a row different.
BAR_VALUES = ["open", "high", "low", "close", "volume"]
ACTION_VALUES = ["value"]
BAR_KEY = ["date"]
ACTION_KEY = ["date", "kind"]


@dataclass
class SymbolData:
    """What a source returns for one symbol over one date window, in as-traded terms.

    ``start`` and ``end`` (inclusive) are the window the source was asked about: a stored row inside
    it that the source no longer reports gets a tombstone.
    """

    symbol: str
    start: pd.Timestamp
    end: pd.Timestamp
    bars: pd.DataFrame                      # date, open, high, low, close, volume
    actions: pd.DataFrame                   # date, kind, value
    checks: dict[str, float] = field(default_factory=dict)  # source-specific validation results

    def __post_init__(self) -> None:
        # One date resolution whatever produced the frames (pandas 3 defaults to microseconds).
        for frame in (self.bars, self.actions):
            frame["date"] = pd.to_datetime(frame["date"]).astype("datetime64[ns]")
        self.start, self.end = pd.Timestamp(self.start), pd.Timestamp(self.end)


def empty_bars() -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.Series(dtype="datetime64[ns]"),
        **{c: pd.Series(dtype="float64") for c in ["open", "high", "low", "close"]},
        "volume": pd.Series(dtype="int64"),
    })


def empty_actions() -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.Series(dtype="datetime64[ns]"),
        "kind": pd.Series(dtype="object"),
        "value": pd.Series(dtype="float64"),
    })
