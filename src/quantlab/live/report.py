"""What a live run did, measured: from the events it logged, the market data it recorded, and the
exchange's own ledger.

* :func:`round_trips`: every position from open to closed, with its P&L in ticks and basis points.
* :func:`execution`: every order, with what it cost against the quote the trader saw (slippage),
  how much of it filled, and how long the exchange took to answer (send to acknowledgement and to
  first fill, on the performance counter).
* :func:`skew`: the features the trader computed live against a replay of the frames it recorded.
  Research and trading share one implementation, and this checks the claim on the run itself:
  every value must be equal to the last bit.
* :func:`reconcile`: every fill the trader booked against the trades the exchange's ledger holds
  for this client, matched by symbol and trade ID: price, size, side and order must agree, and
  nothing may be missing on either side.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..lob.features import FEATURES
from ..lob.store import read_lines

KINDS = ("start", "segment", "row", "order", "sent", "unsent", "ack", "fill", "cancel", "reject", "risk", "equity",
         "wind_down", "stop", "message", "pause", "refresh")


def load_events(folder: str | Path) -> dict[str, pd.DataFrame]:
    """Every event a run logged (``folder`` is ``DATA/live/<session>``), one table per kind, in the
    order logged. Lines in a damaged stretch of a file are lost and counted in ``lost``."""
    trader = Path(folder) / "trader"
    files = sorted([*trader.glob("*.jsonl.gz"), *trader.glob("*.jsonl.gz.part")], key=lambda f: f.name)
    grouped: dict[str, list] = {k: [] for k in KINDS}
    lost = 0
    for path in files:
        for line in read_lines(path):
            if line is None:
                lost += 1
                continue
            event = json.loads(line)
            grouped.setdefault(event["k"], []).append(event)
    tables = {k: pd.DataFrame(v) for k, v in grouped.items()}
    tables["lost"] = pd.DataFrame({"stretches": [lost]})
    return tables


def features_of(rows: pd.DataFrame, symbols: dict[int, str]) -> pd.DataFrame:
    """The live rows as research's feature table: indexed by (date, symbol), FEATURES columns."""
    index = pd.MultiIndex.from_arrays([pd.to_datetime(rows["t"].to_numpy(dtype=np.int64), unit="ns"),
                                       rows["s"].map(lambda s: symbols.get(int(s), str(s))).to_numpy()],
                                      names=["date", "symbol"])
    values = np.array(rows["f"].tolist(), dtype=float).reshape(len(rows), len(FEATURES))
    return pd.DataFrame(values, index=index, columns=FEATURES)


def skew(rows: pd.DataFrame, replayed: pd.DataFrame, symbols: dict[int, str]) -> dict:
    """Live features against replay, on the rows both have. Live can have rows replay does not:
    grid steps sampled between a segment's last frame and the moment the trader learned the
    segment had ended (replay knows where it ended)."""
    live = features_of(rows, symbols)
    common = live.index.intersection(replayed.index)
    a = live.loc[common, FEATURES].to_numpy(dtype=float)
    b = replayed.loc[common, FEATURES].to_numpy(dtype=float)
    different = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    return {"rows_live": int(len(live)), "rows_replayed": int(len(replayed)), "rows_compared": int(len(common)),
            "rows_only_live": int(len(live) - len(common)), "rows_only_replayed": int(len(replayed) - len(common)),
            "values_compared": int(a.size), "values_different": int(different.sum()),
            "features_different": [FEATURES[j] for j in np.flatnonzero(different.any(axis=0))]}


def round_trips(fills: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    """One row per position, from the fill that opened it to the fill that closed it. P&L is in
    ticks x shares (no fees: the exchange charges none), and in basis points of the mid when the
    trader decided to enter, split exactly into what the mid did and what trading cost:

    ``pnl_bps = gross_bps - entry_cost_bps - exit_cost_bps``, where ``gross_bps`` is the mid's move
    (in the position's direction) from the decision to enter to the first decision to exit, and
    each cost is the fill price's distance from the mid at that decision: half the spread, plus
    slippage, plus whatever the mid did while the order was on its way (and, for an exit, between
    a first attempt that missed and the one that filled)."""
    columns = ["symbol", "side", "quantity", "opened", "closed", "held_s", "entry_px", "exit_px", "pnl", "pnl_bps",
               "gross_bps", "entry_cost_bps", "exit_cost_bps", "expected_bps", "entry_mid", "exit_mid",
               "exit_why", "exit_orders"]
    if fills.empty:
        return pd.DataFrame(columns=columns)
    by_id = orders.set_index("id") if not orders.empty else pd.DataFrame(columns=["why", "mid", "expected", "symbol"])
    exits = by_id[by_id["why"] != "enter"] if len(by_id) else by_id
    trips, open_ = [], {}
    for f in fills.itertuples(index=False):
        trip = open_.get(f.s)
        if trip is None:
            trip = open_[f.s] = {"side": f.side, "position": 0, "opened": f.wall, "paid": 0, "got": 0, "entry_q": 0,
                                 "exit_q": 0, "entry_id": f.id}
        trip["position"] += f.side * f.q
        if f.side == trip["side"]:
            trip["paid"] += f.px * f.q
            trip["entry_q"] += f.q
        else:
            trip["got"] += f.px * f.q
            trip["exit_q"] += f.q
        if trip["position"] != 0:
            continue
        del open_[f.s]
        entry = by_id.loc[trip["entry_id"]] if trip["entry_id"] in by_id.index else None
        tried = exits[(exits["symbol"] == f.s) & (exits.index > trip["entry_id"]) & (exits.index <= f.id)]
        side, q = trip["side"], trip["entry_q"]
        entry_px, exit_px = trip["paid"] / q, trip["got"] / trip["exit_q"]
        entry_mid = float(entry["mid"]) if entry is not None else np.nan
        exit_mid = float(tried["mid"].iloc[0]) if len(tried) else np.nan
        trips.append({
            "symbol": f.s, "side": side, "quantity": q, "opened": trip["opened"], "closed": f.wall,
            "held_s": (f.wall - trip["opened"]) / 1e9, "entry_px": entry_px, "exit_px": exit_px,
            "pnl": side * (trip["got"] - trip["paid"]), "pnl_bps": side * (exit_px - entry_px) / entry_mid * 1e4,
            "gross_bps": side * (exit_mid - entry_mid) / entry_mid * 1e4,
            "entry_cost_bps": side * (entry_px - entry_mid) / entry_mid * 1e4,
            "exit_cost_bps": side * (exit_mid - exit_px) / entry_mid * 1e4,
            "expected_bps": float(entry["expected"]) if entry is not None else np.nan,
            "entry_mid": entry_mid, "exit_mid": exit_mid,
            "exit_why": tried["why"].iloc[-1] if len(tried) else "", "exit_orders": int(len(tried))})
    return pd.DataFrame(trips, columns=columns)


def execution(orders: pd.DataFrame, fills: pd.DataFrame, sent: pd.DataFrame, acks: pd.DataFrame) -> pd.DataFrame:
    """One row per order: filled quantity and average price; ``slippage_bps``, what it paid beyond
    the quote it saw when it decided (positive is worse); ``cost_bps``, beyond the mid (half the
    spread plus slippage); and the exchange's latency in microseconds."""
    if orders.empty:
        return pd.DataFrame()
    out = orders[["id", "why", "type", "symbol", "side", "price", "quantity", "grid", "now", "bid", "ask", "mid",
                  "expected"]].set_index("id")
    if not fills.empty:
        f = fills.assign(value=fills["px"] * fills["q"])
        grouped = f.groupby("id")
        out["filled"] = grouped["q"].sum()
        out["avg_px"] = grouped["value"].sum() / out["filled"]
        out["first_fill_perf"] = grouped["perf"].min()
    else:
        out["filled"], out["avg_px"], out["first_fill_perf"] = 0, np.nan, np.nan
    out["filled"] = out["filled"].fillna(0).astype(int)
    if not sent.empty:
        out["sent_perf"] = sent.drop_duplicates("id").set_index("id")["perf"]
        out["sent_wall"] = sent.drop_duplicates("id").set_index("id")["wall"]
    if not acks.empty:
        out["ack_perf"] = acks.drop_duplicates("id").set_index("id")["perf"]
    quote = np.where(out["side"] > 0, out["ask"], out["bid"])
    out["slippage_bps"] = out["side"] * (out["avg_px"] - quote) / out["mid"] * 1e4
    out["cost_bps"] = out["side"] * (out["avg_px"] - out["mid"]) / out["mid"] * 1e4
    if "sent_perf" in out:
        out["ack_us"] = (out.get("ack_perf") - out["sent_perf"]) / 1e3 if "ack_perf" in out else np.nan
        out["fill_us"] = (out["first_fill_perf"] - out["sent_perf"]) / 1e3
        out["decide_to_send_us"] = (out["sent_wall"] - out["now"]) / 1e3
        out["grid_to_send_ms"] = (out["sent_wall"] - out["grid"]) / 1e6
    return out


# ---------------------------------------------------------------------- the exchange's ledger


def read_ledger(path: str | Path, client_id: int, start_ms: int | None = None, end_ms: int | None = None) -> pd.DataFrame:
    """The trades the exchange's ledger (its SQLite file, opened read-only) holds for one client,
    optionally between two times (epoch milliseconds): one row per fill, as the client saw it."""
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    query = """
        SELECT symbol_id AS symbol, trade_id, executed_at, price, quantity AS qty,
               CASE WHEN buyer_id = :client THEN 1 ELSE -1 END AS side,
               CASE WHEN buyer_id = :client THEN buy_order_id ELSE sell_order_id END AS internal_order
        FROM trades
        WHERE (buyer_id = :client OR seller_id = :client) AND executed_at BETWEEN :start AND :end
        ORDER BY executed_at, symbol_id, trade_id"""
    with sqlite3.connect(uri, uri=True) as connection:
        ledger = pd.read_sql_query(query, connection, params={"client": client_id, "start": start_ms or 0,
                                                              "end": end_ms or 2**62})
    ledger["order"] = ledger["internal_order"] & 0xFFFFFFFF          # the client's own order ID
    return ledger.drop(columns="internal_order")


def reconcile(fills: pd.DataFrame, ledger: pd.DataFrame) -> dict:
    """Matches the trader's fills with the ledger's trades by (symbol, trade ID)."""
    ours = (fills.rename(columns={"s": "symbol", "trade": "trade_id", "px": "price", "q": "qty", "id": "order"})
            [["symbol", "trade_id", "price", "qty", "side", "order"]] if not fills.empty
            else pd.DataFrame(columns=["symbol", "trade_id", "price", "qty", "side", "order"]))
    theirs = ledger[["symbol", "trade_id", "price", "qty", "side", "order"]]
    merged = ours.astype("int64").merge(theirs.astype("int64"), on=["symbol", "trade_id"], how="outer",
                                         suffixes=("_ours", "_ledger"), indicator=True)
    both = merged[merged["_merge"] == "both"]
    wrong = both[(both["price_ours"] != both["price_ledger"]) | (both["qty_ours"] != both["qty_ledger"])
                 | (both["side_ours"] != both["side_ledger"]) | (both["order_ours"] != both["order_ledger"])]

    def book(frame: pd.DataFrame) -> tuple[dict, int]:
        signed = frame["side"] * frame["qty"]
        position = signed.groupby(frame["symbol"]).sum()
        return {int(k): int(v) for k, v in position.items()}, int(-(signed * frame["price"]).sum())

    position_ours, cash_ours = book(ours)
    position_ledger, cash_ledger = book(theirs)
    return {"fills": int(len(ours)), "ledger_trades": int(len(theirs)), "matched": int(len(both) - len(wrong)),
            "mismatched": int(len(wrong)), "only_ours": int((merged["_merge"] == "left_only").sum()),
            "only_ledger": int((merged["_merge"] == "right_only").sum()),
            "position_ours": position_ours, "position_ledger": position_ledger,
            "cash_ours": cash_ours, "cash_ledger": cash_ledger,
            "agree": bool(len(wrong) == 0 and len(both) == len(merged) and cash_ours == cash_ledger)}


# ---------------------------------------------------------------------- the dashboard's view


def timing(rows: pd.DataFrame, pauses: pd.DataFrame, refreshes: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """How late the trader decided (the decision lag: grid time to the moment it decided, once per
    grid step), and what held the trading thread up: the pauses it logged, by cause."""
    steps = rows.drop_duplicates("t") if not rows.empty else rows
    lag = steps["lag"].to_numpy(dtype=float) if len(steps) else np.array([])
    out = {"grid_steps": int(len(lag))}
    if len(lag):
        out.update({"lag_ms_median": round(float(np.median(lag)), 3), "lag_ms_p99": round(float(np.quantile(lag, 0.99)), 3),
                    "lag_ms_p999": round(float(np.quantile(lag, 0.999)), 3), "lag_ms_max": round(float(lag.max()), 3),
                    "steps_late_20ms": int((lag > 20).sum()), "steps_late_100ms": int((lag > 100).sum())})
    if not refreshes.empty:
        out.update({"dashboard_draws": int(len(refreshes)), "dashboard_ms_median": round(float(refreshes["ms"].median()), 1),
                    "dashboard_ms_max": round(float(refreshes["ms"].max()), 1)})
    if pauses.empty:
        return out, pd.DataFrame(columns=["what", "thread", "count", "total_ms", "median_ms", "max_ms"])
    by = pauses.groupby(["what", "thread"])["ms"]
    table = pd.DataFrame({"count": by.size(), "total_ms": by.sum().round(1), "median_ms": by.median().round(2),
                          "max_ms": by.max().round(1)}).reset_index().sort_values("total_ms", ascending=False)
    return out, table.reset_index(drop=True)


CAUSES = {"gc0": "garbage collection, young objects", "gc1": "garbage collection, middle generation",
          "gc2": "garbage collection, everything", "frame": "work on a market data frame",
          "idle": "work on a grid step without a new frame", "wait overran": "a wait that ended late"}


def shown_pauses(table: pd.DataFrame) -> pd.DataFrame:
    """The pauses by cause, for people: causes in words, the trading thread called that."""
    return pd.DataFrame({"cause": [CAUSES.get(w, w) for w in table["what"]],
                         "thread": ["trading" if t == "MainThread" else t for t in table["thread"]],
                         "times": table["count"].astype(int).to_numpy(), "total ms": table["total_ms"].to_numpy(),
                         "median ms": table["median_ms"].to_numpy(), "longest ms": table["max_ms"].to_numpy()})


def shown_comparison(table: pd.DataFrame) -> pd.DataFrame:
    """Paper against live, for people: per trip in basis points of the mid, hit rate in percent."""
    out = pd.DataFrame({"run": table["run"], "round trips": table["round_trips"].astype(int).to_numpy()})
    if "pnl" in table:
        out["P&L"] = table["pnl"].round(2).to_numpy()
        out["per trip, bps"] = table["pnl_bps"].round(2).to_numpy()
        out["made money"] = ["" if pd.isna(v) else f"{v:.0%}" for v in table["hit_rate"]]
        out["move, bps"] = table["gross_bps"].round(2).to_numpy()
        out["entry cost, bps"] = table["entry_cost_bps"].round(2).to_numpy()
        out["exit cost, bps"] = table["exit_cost_bps"].round(2).to_numpy()
        out["held, s"] = table["held_s"].round(2).to_numpy()
    return out


def lag_curve(rows: pd.DataFrame) -> pd.DataFrame:
    """The decision lag's tail, as a curve: for each share of grid steps (from all of them down to
    one in ten thousand, or the single latest), the lag that the latest steps of that share reached,
    as observed (the k-th latest step, not an interpolation)."""
    lag = rows.drop_duplicates("t")["lag"].to_numpy(dtype=float) if len(rows) else np.array([])
    if not len(lag):
        return pd.DataFrame(columns=["share_later", "lag_ms"])
    share = np.logspace(0, -4, 81)
    share = np.unique(np.append(share[share >= 1.0 / len(lag)], 1.0 / len(lag)))[::-1]
    latest = np.sort(lag)[::-1]
    k = np.clip(np.round(share * len(lag)).astype(int), 1, len(lag))
    return pd.DataFrame({"share_later": share, "lag_ms": latest[k - 1]})


def feed_quiet(orders: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """For each order, how long the market data had been silent at the worst grid step between
    sending it and its acknowledgement (plus 100 ms): when an acknowledgement is slow and the feed
    went quiet with it, it was the exchange that paused, not the network or the trader."""
    if orders.empty or rows.empty or "ack_us" not in orders:
        return np.full(len(orders), np.nan)
    steps = rows.drop_duplicates("t").sort_values("t")
    t, age = steps["t"].to_numpy(dtype=np.int64), steps["age"].to_numpy(dtype=float)
    out = []
    for sent, ack_us in zip(orders["sent_wall"].to_numpy(dtype=float), orders["ack_us"].to_numpy(dtype=float)):
        if not (math.isfinite(sent) and math.isfinite(ack_us)):
            out.append(np.nan)
            continue
        lo, hi = np.searchsorted(t, sent), np.searchsorted(t, sent + ack_us * 1e3 + 100e6)
        out.append(float(age[lo:hi].max()) if hi > lo else np.nan)
    return np.array(out)


def tables_of(kept: dict) -> dict[str, pd.DataFrame]:
    """The runner's in-memory events (lists of dicts) as tables, like :func:`load_events`."""
    return {k: pd.DataFrame(v) for k, v in kept.items()}


def calibration(rows: pd.DataFrame, horizon_s: float, buckets: int = 10) -> pd.DataFrame:
    """Predicted move against the mid's move over the horizon that followed, by bucket of the
    prediction. ``rows`` needs t, s, mid and e; a row counts when the row ``horizon_s`` later exists."""
    if rows.empty or "e" not in rows:
        return pd.DataFrame(columns=["expected", "realized", "rows"])
    later = rows[["t", "s", "mid"]].assign(t=rows["t"] - int(round(horizon_s * 1e9)))
    joined = rows[["t", "s", "mid", "e"]].merge(later, on=["t", "s"], suffixes=("", "_later"))
    joined = joined[np.isfinite(joined["e"])]
    if len(joined) < buckets * 5:
        return pd.DataFrame(columns=["expected", "realized", "rows"])
    joined["realized"] = (joined["mid_later"] - joined["mid"]) / joined["mid"] * 1e4
    bucket = pd.qcut(joined["e"].rank(method="first"), buckets, labels=False)
    grouped = joined.groupby(bucket)
    return pd.DataFrame({"expected": grouped["e"].mean(), "realized": grouped["realized"].mean(),
                         "rows": grouped.size()}).reset_index(drop=True)


def view_of(events: dict[str, pd.DataFrame], info: dict, state: str, refresh_s: int | None = None,
            extra_tables: list | None = None):
    """What the dashboard shows, from a run's events (live, the runner's memory; after, the log)."""
    from .dashboard import View

    decimals = int(info.get("decimals", 2))
    scale = 10 ** decimals
    symbols = {int(k): v for k, v in info.get("symbols", {}).items()}
    name = lambda s: symbols.get(int(s), str(s))                       # noqa: E731
    equity = events.get("equity", pd.DataFrame())
    positions = None
    if not equity.empty:
        held = pd.DataFrame(list(equity["pos"]), index=equity.index).fillna(0)
        held.columns = [name(c) for c in held.columns]
        positions = pd.concat([equity[["t"]], held], axis=1) if not held.empty else None
    trips = round_trips(events.get("fill", pd.DataFrame()), events.get("order", pd.DataFrame()))
    orders = events.get("order", pd.DataFrame())
    fills = events.get("fill", pd.DataFrame())
    entries = orders[orders["why"] == "enter"] if not orders.empty else orders
    filled_entries = (fills["id"].isin(entries["id"]).sum() if not fills.empty and not entries.empty else 0)
    entered = int(entries["id"].nunique()) if not entries.empty else 0
    entries_with_fill = int(fills.loc[fills["id"].isin(entries["id"]), "id"].nunique()) if filled_entries else 0
    sent, acks = events.get("sent", pd.DataFrame()), events.get("ack", pd.DataFrame())
    latency = np.nan
    if not sent.empty and not acks.empty:
        paired = acks.drop_duplicates("id").merge(sent.drop_duplicates("id"), on="id", suffixes=("_ack", "_sent"))
        if len(paired):
            latency = float(((paired["perf_ack"] - paired["perf_sent"]) / 1e3).median())
    pnl = float(equity["equity"].iloc[-1]) / scale if not equity.empty else 0.0
    risk = events.get("risk", pd.DataFrame())
    rows = events.get("row", pd.DataFrame())
    lag = rows["lag"].to_numpy(dtype=float) if "lag" in rows else np.array([])
    tiles = [
        ("P&L", f"{pnl:+,.2f}", "cash plus positions at the mid"),
        ("Round trips", f"{len(trips):,}", f"{(trips['pnl'] > 0).mean():.0%} made money" if len(trips) else "none yet"),
        ("Average trip", f"{trips['pnl_bps'].mean():+.1f} bps" if len(trips) else "-", "of the mid when it entered"),
        ("Entries filled", f"{entries_with_fill / entered:.0%}" if entered else "-", f"of {entered:,} sent"),
        ("Exchange latency", f"{latency:,.0f} µs" if math.isfinite(latency) else "-", "median, order to acknowledgement"),
        ("Decision lag", f"{np.median(lag):.1f} ms" if len(lag) else "-",
         f"median; 99th percentile {np.quantile(lag, 0.99):.1f} ms" if len(lag) else "grid time to decision"),
        ("Risk events", f"{len(risk):,}", "halts and data losses"),
    ]
    shown = trips.iloc[::-1].head(15) if len(trips) else trips
    trip_table = pd.DataFrame({
        "closed (UTC)": [time.strftime("%H:%M:%S", time.gmtime(t / 1e9)) for t in shown["closed"]],
        "symbol": [name(s) for s in shown["symbol"]], "side": ["long" if s > 0 else "short" for s in shown["side"]],
        "shares": shown["quantity"].astype(int).tolist(), "held s": shown["held_s"].astype(float).tolist(),
        "entry price": (shown["entry_px"] / scale).astype(float).tolist(),
        "exit price": (shown["exit_px"] / scale).astype(float).tolist(),
        "predicted bps": shown["expected_bps"].astype(float).tolist(), "P&L bps": shown["pnl_bps"].astype(float).tolist(),
        "exit reason": shown["exit_why"].tolist()}) if len(shown) else pd.DataFrame()
    risk_table = (pd.DataFrame({"time (UTC)": [time.strftime("%H:%M:%S", time.gmtime(t / 1e9)) for t in risk["t"]],
                                "what": risk["what"], "detail": risk["detail"]}) if not risk.empty else pd.DataFrame())
    model = info.get("model", {})
    kind = model.get("kind") or str(model.get("label", "?")).split("(")[0]
    view = View(title=f"Live trading, session {info.get('session', '')}",
                subtitle=(f"{kind} model, {float(info.get('horizon_s', 5.0)):g} s ahead, trained on recording "
                          f"{model.get('session', '?')}; client {info.get('client_id', '?')}; "
                          f"symbols {', '.join(symbols.values())}"),
                state=state, decimals=decimals, symbols=symbols,
                equity=equity[["t", "equity"]] if not equity.empty else None, positions=positions,
                calibration=calibration(rows, float(info.get("horizon_s", 5.0))),
                tiles=tiles, refresh_s=refresh_s,
                tables=[*(extra_tables or []), ("Latest round trips", trip_table, "Newest first."),
                        ("Risk events", risk_table, "")])
    return view
