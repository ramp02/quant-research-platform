"""An append-only, point-in-time Parquet store.

Layout (Hive-style partitions, readable by DuckDB, pandas, Spark, ...)::

    root/
      bars/symbol=AAPL/v20261203T120000000000.parquet     one file per ingest that changed something
      actions/symbol=AAPL/v20261203T120000000000.parquet
      ingests/v20261203T120000000000-AAPL.parquet          what each ingest did

**Nothing is ever overwritten.** Each ingest compares what the source returned with the latest
stored version of every row, and appends only rows that are new, rows whose values changed
(a *revision*: vendors do correct history), and tombstones for rows the source no longer reports.
Every row carries ``ingested_at``, so the data as it was known at any past moment can be rebuilt
exactly (see ``bars_asof`` in :mod:`quantlab.data.catalog`). A backtest run in June can be re-run
in December on the same numbers, even if the vendor has since changed them.

Re-ingesting unchanged data writes nothing, so updates are idempotent and cheap.

One writer at a time: concurrent ingests into the same store are not supported.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .schema import (ACTION_KEY, ACTION_VALUES, ACTIONS_SCHEMA, BAR_KEY, BAR_VALUES, BARS_SCHEMA,
                     SymbolData)


@dataclass
class IngestResult:
    symbol: str
    ingested_at: pd.Timestamp
    bars_new: int = 0
    bars_revised: int = 0
    bars_deleted: int = 0
    actions_new: int = 0
    actions_revised: int = 0
    actions_deleted: int = 0

    @property
    def changed(self) -> bool:
        return any([self.bars_new, self.bars_revised, self.bars_deleted,
                    self.actions_new, self.actions_revised, self.actions_deleted])


def _version_name(ts: pd.Timestamp) -> str:
    return "v" + ts.strftime("%Y%m%dT%H%M%S%f")


class ParquetStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._last_ingest: pd.Timestamp | None = None

    # ------------------------------------------------------------------ paths

    def _dir(self, table: str, symbol: str) -> Path:
        return self.root / table / f"symbol={symbol}"

    def symbols(self) -> list[str]:
        bars = self.root / "bars"
        if not bars.exists():
            return []
        return sorted(p.name.split("=", 1)[1] for p in bars.iterdir() if p.is_dir() and any(p.glob("*.parquet")))

    # ------------------------------------------------------------------ reading

    def _history(self, table: str, symbol: str) -> pd.DataFrame:
        files = sorted(self._dir(table, symbol).glob("*.parquet"))
        schema = BARS_SCHEMA if table == "bars" else ACTIONS_SCHEMA
        if not files:
            return schema.empty_table().to_pandas()
        df = pd.concat([pq.read_table(f, schema=schema).to_pandas() for f in files], ignore_index=True)
        df["date"] = pd.to_datetime(df["date"])
        return df

    def _latest(self, table: str, symbol: str, key: list[str]) -> pd.DataFrame:
        """Latest version of every row, tombstones included."""
        history = self._history(table, symbol)
        if history.empty:
            return history
        history = history.sort_values("ingested_at", kind="stable")
        return history.drop_duplicates(key, keep="last").sort_values(key).reset_index(drop=True)

    def bars(self, symbol: str) -> pd.DataFrame:
        """Current bars for one symbol (latest versions, no tombstones)."""
        latest = self._latest("bars", symbol, BAR_KEY)
        return latest[~latest["deleted"]].drop(columns=["deleted"]).reset_index(drop=True)

    def actions(self, symbol: str) -> pd.DataFrame:
        latest = self._latest("actions", symbol, ACTION_KEY)
        return latest[~latest["deleted"]].drop(columns=["deleted"]).reset_index(drop=True)

    def last_date(self, symbol: str) -> pd.Timestamp | None:
        bars = self.bars(symbol)
        return None if bars.empty else pd.Timestamp(bars["date"].max())

    # ------------------------------------------------------------------ writing

    def _next_ingest_time(self, requested: pd.Timestamp | None) -> pd.Timestamp:
        ts = pd.Timestamp.now(tz="UTC") if requested is None else pd.Timestamp(requested)
        ts = ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")
        ts = ts.floor("us")
        if self._last_ingest is None:
            names = [p.name[1:22] for p in (self.root / "ingests").glob("v*.parquet")]
            if names:
                self._last_ingest = pd.to_datetime(max(names), format="%Y%m%dT%H%M%S%f").tz_localize("UTC")
        if self._last_ingest is not None and ts <= self._last_ingest:
            ts = self._last_ingest + pd.Timedelta(microseconds=1)  # keep versions strictly ordered
        self._last_ingest = ts
        return ts

    def ingest(self, data: SymbolData, source: str = "unknown",
               ingested_at: pd.Timestamp | None = None) -> IngestResult:
        ts = self._next_ingest_time(ingested_at)
        result = IngestResult(data.symbol, ts)

        bars = data.bars.copy()
        bars["date"] = pd.to_datetime(bars["date"])
        window = (data.start, data.end)
        changes, result.bars_new, result.bars_revised, result.bars_deleted = _diff(
            self._latest("bars", data.symbol, BAR_KEY), bars, BAR_KEY, BAR_VALUES, window)
        self._append("bars", data.symbol, changes, ts, BARS_SCHEMA)

        actions = data.actions.copy()
        actions["date"] = pd.to_datetime(actions["date"])
        # Sources return a symbol's whole action history, so any stored action they omit is gone.
        changes, result.actions_new, result.actions_revised, result.actions_deleted = _diff(
            self._latest("actions", data.symbol, ACTION_KEY), actions, ACTION_KEY, ACTION_VALUES, None)
        self._append("actions", data.symbol, changes, ts, ACTIONS_SCHEMA)

        self._log(result, data, source)
        return result

    def _append(self, table: str, symbol: str, rows: pd.DataFrame, ts: pd.Timestamp, schema: pa.Schema) -> None:
        if rows.empty:
            return
        rows = rows.copy()
        rows["date"] = rows["date"].dt.date
        rows["ingested_at"] = ts
        directory = self._dir(table, symbol)
        directory.mkdir(parents=True, exist_ok=True)
        table_ = pa.Table.from_pandas(rows[schema.names], schema=schema, preserve_index=False)
        tmp = directory / (_version_name(ts) + ".parquet.tmp")
        pq.write_table(table_, tmp)
        tmp.replace(directory / (_version_name(ts) + ".parquet"))  # readers never see a half-written file

    def _log(self, result: IngestResult, data: SymbolData, source: str) -> None:
        directory = self.root / "ingests"
        directory.mkdir(parents=True, exist_ok=True)
        row = pd.DataFrame([{
            "ingested_at": result.ingested_at, "symbol": data.symbol, "source": source,
            "window_start": data.start.date(), "window_end": data.end.date(),
            "bars_new": result.bars_new, "bars_revised": result.bars_revised, "bars_deleted": result.bars_deleted,
            "actions_new": result.actions_new, "actions_revised": result.actions_revised,
            "actions_deleted": result.actions_deleted,
            "checks": json.dumps(data.checks, sort_keys=True),
        }])
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in data.symbol)
        row.to_parquet(directory / f"{_version_name(result.ingested_at)}-{safe}.parquet", index=False)


def _same(a: pd.Series, b: pd.Series) -> np.ndarray:
    if pd.api.types.is_float_dtype(a) or pd.api.types.is_float_dtype(b):
        a, b = a.to_numpy(float), b.to_numpy(float)
        return np.isclose(a, b, rtol=1e-9, atol=1e-9) | (np.isnan(a) & np.isnan(b))
    return (a.to_numpy() == b.to_numpy())


def _diff(current: pd.DataFrame, incoming: pd.DataFrame, key: list[str], values: list[str],
          window: tuple[pd.Timestamp, pd.Timestamp] | None) -> tuple[pd.DataFrame, int, int, int]:
    """Rows to append (with a ``deleted`` flag), and counts of new, revised and deleted rows."""
    incoming = incoming[key + values].drop_duplicates(key, keep="last")
    live = current[~current["deleted"]] if not current.empty else current

    if live.empty:
        rows = incoming.assign(deleted=False)
        return rows, len(rows), 0, 0

    merged = incoming.merge(live[key + values], on=key, how="left", suffixes=("", "_old"), indicator=True)
    is_new = (merged["_merge"] == "left_only").to_numpy()
    unchanged = np.ones(len(merged), dtype=bool)
    for v in values:
        unchanged &= _same(merged[v], merged[f"{v}_old"])
    is_revised = ~is_new & ~unchanged
    upserts = merged.loc[is_new | is_revised, key + values].assign(deleted=False)

    gone = live.merge(incoming[key], on=key, how="left", indicator=True)
    gone = gone[gone["_merge"] == "left_only"]
    if window is not None:
        gone = gone[(gone["date"] >= window[0]) & (gone["date"] <= window[1])]
    tombstones = gone[key + values].assign(deleted=True)

    rows = pd.concat([upserts, tombstones], ignore_index=True)
    return rows, int(is_new.sum()), int(is_revised.sum()), len(tombstones)
