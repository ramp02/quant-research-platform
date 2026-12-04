"""Order-book features, computed one event at a time.

There is one implementation. A live trader feeds it each frame as it arrives; research gets its
features by replaying a recording through it (:func:`replay`), so the two can never disagree. It
only ever sees events that have arrived, so a feature at time t cannot depend on anything after t.
The tests check it against an independent vectorised implementation, and replay a recording cut
short to show that no feature changes.

Every window sum is kept in integers (shares, ticks, half-ticks squared), so a running sum is
exact however long the session: nothing drifts.

Units: prices are integer ticks; features measured in price are in basis points of the mid.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_right
from collections import deque

import numpy as np
import pandas as pd

from ..dataset import LABEL_COLUMNS, Dataset, check_no_leak
from .store import DEPTH, Session

SECOND = 1_000_000_000
CAP = 30.0                       # seconds: "since" features stop counting here

FEATURES = [
    # the book now
    "spread_ticks", "spread_bps", "imbalance_1", "imbalance_3", "imbalance_10", "micro_offset_bps",
    "depth_ratio_5", "depth_5", "bid_gap", "ask_gap",
    # order flow: changes at the best quotes (Cont, Kukanov and Stoikov 2014) and trades
    "ofi_1s", "ofi_5s", "trade_imbalance_1s", "trade_imbalance_5s", "trade_imbalance_30s", "trade_rate_5s",
    "volume_5s", "last_trade_bps", "vwap_5s_bps",
    # the mid's own recent path
    "ret_1s", "ret_5s", "ret_30s", "vol_30s", "mid_vs_mean_30s", "since_trade", "since_move",
]
EXTRA = ["mid", "bid", "ask", "segment"]
WARMUP_S = 30.0                  # the longest window: a segment's first 30 seconds give no rows
VERSION = "1"                    # bump when a feature's definition changes
FINGERPRINT = hashlib.sha256(f"{VERSION}:{','.join(FEATURES)}".encode()).hexdigest()[:12]


class _Window:
    """Integer sums over the events of the last ``span`` nanoseconds: times in (t - span, t]."""

    __slots__ = ("span", "items", "sums")

    def __init__(self, span: int, width: int):
        self.span = span
        self.items: deque = deque()
        self.sums = [0] * width

    def add(self, t: int, values: tuple) -> None:
        self.items.append((t, values))
        sums = self.sums
        for i, v in enumerate(values):
            sums[i] += v

    def at(self, t: int) -> list:
        cutoff, items, sums = t - self.span, self.items, self.sums
        while items and items[0][0] <= cutoff:
            for i, v in enumerate(items.popleft()[1]):
                sums[i] -= v
        return sums


class _Symbol:
    """Everything the features need to remember about one symbol."""

    def __init__(self):
        self.has_book = False
        self.bid_px = self.bid_qty = self.ask_px = self.ask_qty = None
        self.bid_levels = self.ask_levels = 0
        self.best = None                       # (bid, bid qty, ask, ask qty) of the last two-sided book
        self.mid2 = None                       # mid in half ticks (an integer)
        self.ofi = (_Window(SECOND, 1), _Window(5 * SECOND, 1))
        self.trades = (_Window(SECOND, 2), _Window(5 * SECOND, 4), _Window(30 * SECOND, 2))
        self.moves = _Window(30 * SECOND, 1)   # squared mid changes, half ticks
        self.mids = _Window(30 * SECOND, 2)    # mid (half ticks) and a count, for the mean
        self.hist_t: list[int] = []            # mid after every book event, for the mid some time ago
        self.hist_mid2: list[int] = []
        self.hist_start = 0
        self.last_trade_px = None
        self.last_trade_t = None
        self.last_move_t = None


class FeatureEngine:
    """Online features for several symbols. Feed it events in the order they arrived; ask for the
    features at any time no earlier than the last event."""

    def __init__(self, symbols):
        self.symbols = list(symbols)
        self.reset(None)

    def reset(self, t: int | None) -> None:
        """Forget everything: after a reconnection or lost frames, the windows would span the gap."""
        self.state = {s: _Symbol() for s in self.symbols}
        self.since = t

    def add(self, symbol: int) -> None:
        """A symbol first seen after the engine started (a live trader learns the symbols from the
        feed). Its state starts empty, exactly as if it had been known from the start."""
        if symbol not in self.state:
            self.symbols = sorted([*self.symbols, symbol])
            self.state[symbol] = _Symbol()

    # ------------------------------------------------------------------ events

    def on_book(self, symbol: int, t: int, bid_px, bid_qty, ask_px, ask_qty, bid_levels: int, ask_levels: int):
        s = self.state[symbol]
        s.bid_px, s.bid_qty, s.ask_px, s.ask_qty = bid_px, bid_qty, ask_px, ask_qty
        s.bid_levels, s.ask_levels = bid_levels, ask_levels
        s.has_book = bid_levels > 0 and ask_levels > 0
        if not s.has_book:
            return
        bid, bq, ask, aq = int(bid_px[0]), int(bid_qty[0]), int(ask_px[0]), int(ask_qty[0])
        mid2 = bid + ask
        if s.best is not None:
            pb, pbq, pa, paq = s.best
            # order flow imbalance: demand added at the bid minus supply added at the ask
            e = (bq if bid >= pb else 0) - (pbq if bid <= pb else 0) - (aq if ask <= pa else 0) + (paq if ask >= pa else 0)
            s.ofi[0].add(t, (e,))
            s.ofi[1].add(t, (e,))
            if mid2 != s.mid2:
                s.moves.add(t, ((mid2 - s.mid2) ** 2,))
                s.last_move_t = t
        s.best = (bid, bq, ask, aq)
        s.mid2 = mid2
        s.mids.add(t, (mid2, 1))
        s.hist_t.append(t)
        s.hist_mid2.append(mid2)

    def on_trades(self, symbol: int, t: int, signed: int, volume: int, count: int, notional: int, last_price: int):
        """One frame's trades in a symbol, summed: ``signed`` is buyer-initiated minus
        seller-initiated volume, ``notional`` the sum of price times quantity."""
        s = self.state[symbol]
        s.trades[0].add(t, (signed, volume))
        s.trades[1].add(t, (signed, volume, count, notional))
        s.trades[2].add(t, (signed, volume))
        s.last_trade_px, s.last_trade_t = last_price, t

    # ------------------------------------------------------------------ features

    def sample(self, symbol: int, t: int) -> list[float] | None:
        """The features at time ``t``, or None while one side of the book is empty."""
        s = self.state[symbol]
        if not s.has_book:
            return None
        bp, bq, ap, aq = s.bid_px, s.bid_qty, s.ask_px, s.ask_qty
        bid, ask = int(bp[0]), int(ap[0])
        mid = (bid + ask) / 2
        spread = ask - bid
        b1, a1 = int(bq[0]), int(aq[0])
        b3, a3 = int(bq[:3].sum()), int(aq[:3].sum())
        b5, a5 = int(bq[:5].sum()), int(aq[:5].sum())
        b10, a10 = int(bq.sum()), int(aq.sum())
        micro = (bid * a1 + ask * b1) / (b1 + a1)
        bid_gap = float(bid - int(bp[1])) if s.bid_levels > 1 else np.nan
        ask_gap = float(int(ap[1]) - ask) if s.ask_levels > 1 else np.nan
        depth = (b1 + a1) / 2

        ofi1 = s.ofi[0].at(t)[0]
        ofi5 = s.ofi[1].at(t)[0]
        signed1, volume1 = s.trades[0].at(t)
        signed5, volume5, count5, notional5 = s.trades[1].at(t)
        signed30, volume30 = s.trades[2].at(t)
        moves = s.moves.at(t)[0]
        mids, count = s.mids.at(t)

        # the mid as it was 1, 5 and 30 seconds ago
        times, start = s.hist_t, s.hist_start
        while start + 1 < len(times) and times[start + 1] <= t - 30 * SECOND:
            start += 1
        s.hist_start = start
        if start > 4096:
            del s.hist_t[:start], s.hist_mid2[:start]
            s.hist_start = start = 0
        past = []
        for span in (SECOND, 5 * SECOND, 30 * SECOND):
            i = bisect_right(times, t - span, start) - 1
            past.append(s.hist_mid2[i] / 2 if i >= start and times[i] <= t - span else np.nan)

        bps = 1e4 / mid
        since = self.since if self.since is not None else t
        mean = mids / count / 2 if count else mid          # no update for 30 s: the mid has been the mid
        return [
            float(spread), spread * bps, (b1 - a1) / (b1 + a1), (b3 - a3) / (b3 + a3), (b10 - a10) / (b10 + a10),
            (micro - mid) * bps, float(np.log(b5 / a5)), float(np.log(b5 + a5)), bid_gap, ask_gap,
            ofi1 / depth, ofi5 / depth,
            signed1 / volume1 if volume1 else 0.0, signed5 / volume5 if volume5 else 0.0,
            signed30 / volume30 if volume30 else 0.0, count5 / 5.0, float(np.log1p(volume5)),
            (s.last_trade_px - mid) * bps if s.last_trade_px is not None else np.nan,
            (notional5 / volume5 - mid) * bps if volume5 else 0.0,
            (mid - past[0]) / past[0] * 1e4, (mid - past[1]) / past[1] * 1e4, (mid - past[2]) / past[2] * 1e4,
            float(np.sqrt(moves)) / 2 * bps, (mid - mean) * bps,
            min((t - (s.last_trade_t if s.last_trade_t is not None else since)) / SECOND, CAP),
            min((t - (s.last_move_t if s.last_move_t is not None else since)) / SECOND, CAP),
            mid, float(bid), float(ask),
        ]


def trade_batches(trades: pd.DataFrame) -> pd.DataFrame:
    """Each frame's trades per symbol, summed, with the price of the last one."""
    if trades.empty:
        return pd.DataFrame(columns=["frame", "symbol", "signed", "volume", "count", "notional", "last_price"])
    t = trades.assign(signed=trades["side"] * trades["qty"], notional=trades["price"] * trades["qty"])
    grouped = t.sort_values(["frame", "symbol", "id"]).groupby(["frame", "symbol"], sort=True)
    return grouped.agg(signed=("signed", "sum"), volume=("qty", "sum"), count=("qty", "size"),
                       notional=("notional", "sum"), last_price=("price", "last")).reset_index()


def replay(session: Session, grid_ms: int = 100, warmup_s: float = WARMUP_S,
           until_ns: int | None = None) -> pd.DataFrame:
    """Features every ``grid_ms`` for every symbol, from the frames as they arrived.

    A row at time g uses the frames received at or before g. Nothing is sampled while
    disconnected, nor for ``warmup_s`` after the start of each segment (a (re)connection, or the
    frame after a stretch that could not be read), while the windows fill. ``until_ns`` replays
    only the frames received by then, as if the recording had stopped there.
    """
    step = grid_ms * 1_000_000
    symbols = sorted(session.symbols)
    engine = FeatureEngine(symbols)
    frames = session.frames
    if until_ns is not None:
        frames = frames[frames["recv_ns"] <= until_ns]
    received = frames["recv_ns"].to_numpy()
    segment = frames["segment"].to_numpy()
    numbers = frames.index.to_numpy()

    books = session.books
    book_frame = books["frame"].to_numpy()
    book_symbol = books["symbol"].to_numpy()
    book_counts = books[["bid_levels", "ask_levels"]].to_numpy()
    levels = books[[c for side in ("bid", "ask") for kind in ("px", "qty")
                    for c in (f"{side}_{kind}_{i}" for i in range(1, DEPTH + 1))]].to_numpy()
    batches = trade_batches(session.trades)
    batch_frame = batches["frame"].to_numpy()
    batch_values = batches[["symbol", "signed", "volume", "count", "notional", "last_price"]].to_numpy(np.int64)

    times, rows, segments = [], [], []
    bi = ti = 0
    current, warm_from = None, None
    grid = None
    for k in range(len(numbers)):
        t, number = int(received[k]), int(numbers[k])
        if segment[k] != current:
            current = segment[k]
            engine.reset(t)
            warm_from = t + int(warmup_s * SECOND)
            grid = -(-warm_from // step) * step            # the first grid time once warm
        while grid < t:
            for symbol in symbols:
                values = engine.sample(symbol, grid)
                if values is not None:
                    times.append(grid)
                    rows.append([symbol, *values])
                    segments.append(current)
            grid += step
        while bi < len(book_frame) and book_frame[bi] < number:
            bi += 1
        while bi < len(book_frame) and book_frame[bi] == number:
            row = levels[bi]
            engine.on_book(int(book_symbol[bi]), t, row[0:DEPTH], row[DEPTH:2 * DEPTH], row[2 * DEPTH:3 * DEPTH],
                           row[3 * DEPTH:], int(book_counts[bi, 0]), int(book_counts[bi, 1]))
            bi += 1
        while ti < len(batch_frame) and batch_frame[ti] < number:
            ti += 1
        while ti < len(batch_frame) and batch_frame[ti] == number:
            symbol, signed, volume, count, notional, last = (int(v) for v in batch_values[ti])
            engine.on_trades(symbol, t, signed, volume, count, notional, last)
            ti += 1
        # the last frame of a segment: sample up to it, and not beyond (what came next is unknown)
        if k + 1 == len(numbers) or segment[k + 1] != current:
            while grid <= t:
                for symbol in symbols:
                    values = engine.sample(symbol, grid)
                    if values is not None:
                        times.append(grid)
                        rows.append([symbol, *values])
                        segments.append(current)
                grid += step
    columns = ["symbol", *FEATURES, "mid", "bid", "ask"]
    out = pd.DataFrame(rows, columns=columns)
    out["segment"] = np.asarray(segments, dtype=np.int64)
    out["symbol"] = out["symbol"].map(session.symbols)
    out.index = pd.MultiIndex.from_arrays([pd.to_datetime(np.asarray(times, dtype=np.int64), unit="ns"),
                                           out.pop("symbol")], names=["date", "symbol"])
    return out


def mid_labels(samples: pd.DataFrame, horizon_s: float, grid_ms: int = 100) -> pd.DataFrame:
    """The mid's change over the next ``horizon_s`` seconds, in basis points, for each row whose
    future mid was sampled in the same segment: known at the row's time plus the horizon."""
    step = pd.Timedelta(milliseconds=grid_ms)
    k = int(round(horizon_s * 1000 / grid_ms))
    if k < 1:
        raise ValueError("the horizon must be at least one grid step")
    horizon = k * step
    frame = samples[["mid", "segment"]].reset_index().sort_values(["symbol", "date"], kind="stable")
    same = frame.groupby(["symbol", "segment"], sort=False)
    future_mid = same["mid"].shift(-k)
    future_date = same["date"].shift(-k)
    valid = future_date == frame["date"] + horizon            # nothing missing in between
    label = ((future_mid - frame["mid"]) / frame["mid"] * 1e4).where(valid)
    # ``entry`` is the first grid step whose mid change counts, as a daily label enters the next day
    out = pd.DataFrame({"label": label.to_numpy(), "ret": label.to_numpy(), "entry": (frame["date"] + step).to_numpy(),
                        "t1": (frame["date"] + horizon).to_numpy(), "end": (frame["date"] + horizon).to_numpy(),
                        "weight": 1.0},
                       index=pd.MultiIndex.from_frame(frame[["date", "symbol"]]))
    return out.dropna(subset=["label"]).sort_index()


def dataset(samples: pd.DataFrame, horizon_s: float, grid_ms: int = 100, info: dict | None = None) -> Dataset:
    """A training dataset: the features at each grid time joined to the mid's change over the next
    ``horizon_s`` seconds. Rows with a missing feature or no label yet are dropped, and every row is
    checked to end after its own decision time, as for the daily datasets."""
    labels = mid_labels(samples, horizon_s, grid_ms)
    frame = samples[FEATURES].join(labels, how="inner")
    frame = frame[frame[FEATURES].notna().all(axis=1)].copy()
    check_no_leak(frame)
    dates = frame.index.get_level_values("date")
    meta = {
        "feature_set": "lob", "fingerprint": FINGERPRINT, "label_name": f"mid_{horizon_s:g}s",
        "label": {"kind": "mid change, bps", "horizon_s": horizon_s, "grid_ms": grid_ms},
        "start": str(dates.min()) if len(frame) else None, "end": str(dates.max()) if len(frame) else None,
        "rows": len(frame), "symbols": sorted(frame.index.get_level_values("symbol").unique()),
        "decision": "features use the frames received by the row's time; the label is the mid's change after it",
        **(info or {}),
    }
    return Dataset(frame[FEATURES + LABEL_COLUMNS], list(FEATURES), meta)


def truncation_audit(session: Session, cuts: int = 4, grid_ms: int = 100, build=replay) -> pd.DataFrame:
    """Replays the session cut short at ``cuts`` evenly spaced times and compares every row up to
    each cut with the full replay. A feature that used any later frame would change; the table
    counts the values that did (``build`` swaps in another replay, to show the audit catching one
    that peeks)."""
    full = build(session, grid_ms=grid_ms)
    rows = []
    for cut in np.linspace(session.start_ns, session.end_ns, cuts + 2)[1:-1].astype(np.int64):
        part = build(session, grid_ms=grid_ms, until_ns=int(cut))
        common = part.index.intersection(full.index)
        a, b = part.loc[common, FEATURES], full.loc[common, FEATURES]
        changed = ~((a == b) | (a.isna() & b.isna()))
        rows.append({"cut": pd.Timestamp(int(cut)), "rows": len(common), "values_changed": int(changed.to_numpy().sum()),
                     "features_changed": ", ".join(c for c in FEATURES if changed[c].any())})
    return pd.DataFrame(rows)
