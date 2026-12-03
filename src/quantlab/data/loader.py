"""Keeps the store up to date from a source.

``update`` asks the source only for what is missing, plus an overlap window of recent days that
are fetched again on purpose: vendors correct recent data (late prints, volume revisions), and the
store records any change as a revision instead of silently keeping the old value.

New splits need no special handling. The store holds as-traded prices, which a later split does not
change, so history never has to be downloaded again.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from .sources import Source
from .store import IngestResult, ParquetStore

log = logging.getLogger(__name__)

#: Above this, a source's own adjusted prices disagree with ours by more than rounding.
VENDOR_ADJ_TOLERANCE = 1e-3


@dataclass
class Loader:
    store: ParquetStore
    source: Source
    default_start: str = "2000-01-01"
    overlap_days: int = 14

    def fetch(self, symbols: list[str], start: str | pd.Timestamp, end: str | pd.Timestamp | None = None
              ) -> list[IngestResult]:
        end_ts = pd.Timestamp(end) if end is not None else _today()
        return [self._ingest(s, pd.Timestamp(start), end_ts) for s in symbols]

    def update(self, symbols: list[str] | None = None, end: str | pd.Timestamp | None = None
               ) -> list[IngestResult]:
        """Brings each symbol (default: every stored symbol) up to ``end`` (default: today)."""
        end_ts = pd.Timestamp(end) if end is not None else _today()
        results = []
        for symbol in symbols or self.store.symbols():
            last = self.store.last_date(symbol)
            start = pd.Timestamp(self.default_start) if last is None else last - pd.Timedelta(days=self.overlap_days)
            results.append(self._ingest(symbol, start, end_ts))
        return results

    def _ingest(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> IngestResult:
        data = self.source.fetch(symbol, start, end)
        error = data.checks.get("vendor_adj_close_max_rel_error")
        if error is not None and error > VENDOR_ADJ_TOLERANCE:
            log.warning("%s: our adjusted close differs from %s's by up to %.3f%%",
                        symbol, self.source.name, 100 * error)
        result = self.store.ingest(data, source=self.source.name)
        log.info("%s %s..%s: %d new, %d revised, %d deleted bars; %d new actions", symbol, start.date(),
                 end.date(), result.bars_new, result.bars_revised, result.bars_deleted, result.actions_new)
        return result


#: US equities close at 16:00 New York time; vendors settle the day's bar a little later.
SESSION_SETTLED = pd.Timedelta(hours=16, minutes=30)


def last_completed_session(now: pd.Timestamp | None = None) -> pd.Timestamp:
    """The latest date whose daily bar is final.

    Downloading during market hours returns a partial bar for today, whose high, low, close and
    volume are still changing (it can even have an open below its low). Storing it would record a
    "revision" on every later download, so the default end date stops at yesterday until the
    session has closed.
    """
    now = pd.Timestamp.now(tz="America/New_York") if now is None else now.tz_convert("America/New_York")
    today = now.tz_localize(None).normalize()
    return today if now.tz_localize(None) - today >= SESSION_SETTLED else today - pd.Timedelta(days=1)


def _today() -> pd.Timestamp:
    return last_completed_session()
