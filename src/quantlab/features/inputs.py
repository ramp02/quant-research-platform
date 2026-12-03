"""The causal inputs every feature and label is computed from.

Features never see adjusted prices. Backward-adjusted prices (the kind charts show) are computed
with knowledge of the *future*: a 2000 price is scaled down by every split and dividend after 2000.
A feature built on their level leaks the future (a stock that later split many times, i.e. one that
went on to do well, has a tiny adjusted price in 2000). Instead, everything here is built from
**per-bar quantities** that use only that bar and the one before it, plus the corporate actions
going ex on that bar, all of which are known by the bar's close:

==============  ===========================================================================
``r_cc``        close-to-close total return: ``s * (C + D) / C_prev - 1`` (s = split ratio,
                D = dividend per post-split share, both going ex on this bar)
``lr``          ``log(1 + r_cc)``
``r_oo``        open-to-open total return: ``s * (O + D) / O_prev - 1`` (what a position
                entered at the previous open earns by this open; used by labels)
``r_on``        overnight return: ``s * (O + D) / C_prev - 1``
``r_id``        intraday return: ``C / O - 1``
``hl``          ``log(H / L)``, the bar's range
``dv``          dollar volume, ``C * V`` (as traded, so a split leaves it unchanged)
``mkt_lr``      the benchmark's log return over the same interval (summed when this symbol
                skipped days the benchmark traded)
==============  ===========================================================================

Every one of these is unchanged by a split (prices halve, volume doubles, ``s = 2`` on the day),
which a test checks bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.catalog import Catalog

PANEL_COLUMNS = ["symbol", "date", "open", "high", "low", "close", "volume", "split_ratio", "dividend"]


def load_panel(catalog: Catalog, symbols: list[str] | None = None, end: str | None = None,
               as_of: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """As-traded bars with each bar's split ratio and dividend, one row per symbol and date.

    Load the whole history (features need warm-up); restrict dates after computing. ``as_of`` loads
    the data exactly as it was known at that time (see :mod:`quantlab.data.store`).
    """
    source = "panel" if as_of is None else "panel_asof(?::TIMESTAMPTZ)"
    params: list = []
    if as_of is not None:
        ts = pd.Timestamp(as_of)
        params.append((ts.tz_localize("UTC") if ts.tz is None else ts).isoformat())
    where = []
    if symbols:
        where.append(f"symbol IN ({', '.join('?' for _ in symbols)})")
        params += list(symbols)
    if end:
        where.append("date <= ?::DATE")
        params.append(end)
    clause = ("WHERE " + " AND ".join(where)) if where else ""
    df = catalog.sql(f"SELECT {', '.join(PANEL_COLUMNS)} FROM {source} {clause} ORDER BY symbol, date", params)
    return normalize_panel(df)


def normalize_panel(df: pd.DataFrame) -> pd.DataFrame:
    df = df[PANEL_COLUMNS].copy()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    for c in ["open", "high", "low", "close", "split_ratio", "dividend"]:
        df[c] = df[c].astype(float)
    df["volume"] = df["volume"].astype(float)
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


@dataclass
class Market:
    """The benchmark's per-bar log returns, used to align it to each symbol's own dates."""

    dates: np.ndarray        # datetime64[ns], sorted
    lr: np.ndarray

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> "Market":
        x = prepare(frame)
        return cls(x.dates.to_numpy("datetime64[ns]"), x.lr)


@dataclass
class Inputs:
    dates: pd.DatetimeIndex
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    split: np.ndarray
    dividend: np.ndarray
    r_cc: np.ndarray
    lr: np.ndarray
    r_oo: np.ndarray
    lr_oo: np.ndarray
    r_on: np.ndarray
    r_id: np.ndarray
    hl: np.ndarray
    dv: np.ndarray
    mkt_lr: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.dates)


def _previous(x: np.ndarray) -> np.ndarray:
    return np.concatenate([[np.nan], x[:-1]])


def prepare(frame: pd.DataFrame, market: Market | None = None) -> Inputs:
    """Per-bar quantities for one symbol (``frame`` holds one symbol's panel rows, sorted by date)."""
    dates = pd.DatetimeIndex(frame["date"]).as_unit("ns")
    if not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError("frame must hold one symbol's bars, sorted by date, one per day")
    o, h, l, c = (frame[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = frame["volume"].to_numpy(float)
    s = frame["split_ratio"].to_numpy(float)
    d = frame["dividend"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_cc = s * (c + d) / _previous(c) - 1
        r_oo = s * (o + d) / _previous(o) - 1
        r_on = s * (o + d) / _previous(c) - 1
        r_id = c / o - 1
        hl = np.log(h / l)
        dv = c * v
        dv[~(dv > 0)] = np.nan
        x = Inputs(dates, o, h, l, c, v, s, d, r_cc, np.log1p(r_cc), r_oo, np.log1p(r_oo), r_on, r_id, hl, dv)
    if market is not None:
        x.mkt_lr = align_market(x.dates.to_numpy("datetime64[ns]"), market)
    return x


def align_market(dates: np.ndarray, market: Market) -> np.ndarray:
    """The benchmark's log return from each of ``dates``' previous date to that date.

    Usually that is the benchmark's own return on the same day. Where this symbol skipped days the
    benchmark traded (a halt), its return spans several benchmark days, so those are summed. The
    sums use only the few returns inside the gap, so the result never depends on older history.
    """
    n = len(dates)
    out = np.full(n, np.nan)
    if n == 0 or len(market.dates) == 0:
        return out
    pos = np.searchsorted(market.dates, dates)
    found = (pos < len(market.dates)) & (market.dates[np.clip(pos, 0, len(market.dates) - 1)] == dates)
    out[found] = market.lr[pos[found]]
    prev_found = np.concatenate([[False], found[:-1]])
    prev_pos = np.concatenate([[-1], pos[:-1]])
    out[~prev_found] = np.nan                      # no aligned previous date: no comparable return
    for i in np.flatnonzero(found & prev_found & (pos - prev_pos > 1)):
        out[i] = market.lr[prev_pos[i] + 1: pos[i] + 1].sum()
    return out
