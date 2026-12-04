"""Checks on a recorded session: what the feed got wrong, and what the recording missed.

Each problem found is a row: the check, the symbol (or -1 for the whole session), how many times
it happened, and an example. A clean session returns an empty table, and :func:`latency` reports
how late the data arrived.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .store import DEPTH, Session

STALL_NS = 5_000_000_000          # the exchange only sends a frame when something changed, so a quiet
                                  # second is normal; five seconds of nothing while connected is not


def _row(check: str, symbol: int, count: int, example: str) -> dict:
    return {"check": check, "symbol": symbol, "count": int(count), "example": example}


def check(session: Session) -> pd.DataFrame:
    rows = []
    frames = session.frames
    received = frames["recv_ns"].to_numpy()
    connection = frames["connection"].to_numpy()

    backwards = np.flatnonzero(np.diff(received) < 0)
    if len(backwards):
        rows.append(_row("receive time went backwards", -1, len(backwards), f"after frame {backwards[0]}"))
    same = connection[1:] == connection[:-1]
    stalls = np.flatnonzero(same & (np.diff(received) > STALL_NS))
    if len(stalls):
        longest = np.diff(received)[stalls].max() / 1e9
        rows.append(_row("no frame for over 5 seconds", -1, len(stalls), f"longest {longest:.1f} s"))
    holes = session.counts.get("holes", 0)
    if holes:
        segment = frames["segment"].to_numpy()
        after = np.flatnonzero(same & (segment[1:] != segment[:-1]))
        lost = np.diff(received)[after].sum() / 1e9
        unreadable = session.counts.get("frames_unreadable", 0)
        rows.append(_row("stretch of the recording unreadable", -1, holes,
                         f"{lost:.1f} s between the frames either side; {unreadable} unreadable frame(s)"))
    if session.info is not None and session.info.recompressed:
        rows.append(_row("gzip member failed its check in memory", -1, session.info.recompressed,
                         "compressed again before it was written"))
    gaps = session.info.gaps if session.info is not None else []
    if gaps:
        lost = sum(((g.back_ns or g.lost_ns) - g.lost_ns) for g in gaps) / 1e9
        rows.append(_row("disconnected", -1, len(gaps), f"{lost:.1f} s in all; first: {gaps[0].reason}"))

    books = session.books
    for symbol, book in books.groupby("symbol"):
        bid, ask = book["bid_px_1"].to_numpy(), book["ask_px_1"].to_numpy()
        both = (book["bid_levels"].to_numpy() > 0) & (book["ask_levels"].to_numpy() > 0)
        crossed = both & (bid >= ask)
        if crossed.any():
            i = np.flatnonzero(crossed)[0]
            rows.append(_row("crossed or locked book", symbol, crossed.sum(),
                             f"frame {book['frame'].iloc[i]}: bid {bid[i]} ask {ask[i]}"))
        one_sided = ~both
        if one_sided.any():
            rows.append(_row("one side of the book empty", symbol, one_sided.sum(),
                             f"frame {book['frame'].iloc[np.flatnonzero(one_sided)[0]]}"))
        unsorted = np.zeros(len(book), dtype=bool)
        bad_quantity = np.zeros(len(book), dtype=bool)
        for side, step in (("bid", -1), ("ask", 1)):
            levels = book[f"{side}_levels"].to_numpy()
            prices = book[[f"{side}_px_{i}" for i in range(1, DEPTH + 1)]].to_numpy()
            quantities = book[[f"{side}_qty_{i}" for i in range(1, DEPTH + 1)]].to_numpy()
            present = np.arange(DEPTH)[None, :] < levels[:, None]
            ordered = step * np.diff(prices, axis=1) > 0
            unsorted |= (~ordered & present[:, 1:]).any(axis=1)
            bad_quantity |= ((quantities <= 0) & present).any(axis=1)
        if unsorted.any():
            rows.append(_row("price levels out of order", symbol, unsorted.sum(),
                             f"frame {book['frame'].iloc[np.flatnonzero(unsorted)[0]]}"))
        if bad_quantity.any():
            rows.append(_row("level with no quantity", symbol, bad_quantity.sum(),
                             f"frame {book['frame'].iloc[np.flatnonzero(bad_quantity)[0]]}"))

    for symbol, trades in session.trades.groupby("symbol"):
        ids = np.sort(trades["id"].to_numpy())
        missing = np.diff(ids) - 1
        if (missing > 0).any():
            first = np.flatnonzero(missing > 0)[0]
            rows.append(_row("trades missing (id gaps)", symbol, missing.sum(),
                             f"after id {ids[first]}, {missing[first]} missing"))
        late = trades["time_ms"].to_numpy() * 1_000_000 - trades["recv_ns"].to_numpy()
        if (late > 1_000_000).any():                    # exchange time after receipt: clocks disagree
            rows.append(_row("trade received before its exchange time", symbol, (late > 1_000_000).sum(),
                             f"by up to {late.max() / 1e6:.0f} ms"))
    return pd.DataFrame(rows, columns=["check", "symbol", "count", "example"])


def latency(session: Session) -> pd.Series:
    """Milliseconds from a trade at the exchange to its arrival here, over the trades that came in
    live updates (a snapshot's trades are history, not latency). The exchange batches its feed
    every 50 ms, so that is most of it."""
    snapshots = session.snapshot_frames()
    live = session.trades[~session.trades["frame"].isin(snapshots)]
    ms = (live["recv_ns"].to_numpy() - live["time_ms"].to_numpy() * 1_000_000) / 1e6   # integers first: exact
    if not len(ms):
        return pd.Series(dtype=float)
    return pd.Series({"trades": len(ms), "median": np.median(ms), "p90": np.percentile(ms, 90),
                      "p99": np.percentile(ms, 99), "max": ms.max()})
