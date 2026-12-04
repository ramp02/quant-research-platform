"""``quantlab live``: train the order-book model for trading, try it on paper, trade it on the
exchange, and report on a run.

    quantlab live train [SESSION] --model lightgbm      walk-forward record, calibration, final fit
    quantlab live paper MODEL [SESSION]                 the strategy on a recording, filled on paper
    quantlab live run MODEL --minutes 60                trade the exchange (and record what it sent)
    quantlab live report [RUN] --ledger FILE            what a run did, against replay and the ledger
    quantlab live demo --exchange PATH --minutes 5      the exchange, its bots and a run, on this machine

Models are saved in ``DATA/live/models/<name>``; runs in ``DATA/live/<session>``. A run is a client
of the exchange: it connects out to the order port and the market data WebSocket and listens on
nothing.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..lob import evaluate
from ..lob.features import FEATURES, WARMUP_S, dataset, replay
from ..lob.recorder import Recorder, session_name
from ..lob.store import LobStore
from .model import KINDS, LiveModel, train
from .report import (calibration, execution, feed_quiet, lag_curve, load_events, read_ledger, reconcile, round_trips,
                     shown_comparison, shown_pauses, skew, tables_of, timing, view_of)
from .risk import RiskLimits
from .trader import LookupPredictor, ModelPredictor, Strategy, Trader, paper


def add_parser(sub) -> None:
    p = sub.add_parser("live", help="train for trading, paper-trade, trade the exchange live, report on a run")
    lsub = p.add_subparsers(dest="action", required=True)
    q = lsub.add_parser("train", help="out-of-sample record, calibration and final fit of a model on a recording")
    q.add_argument("session", nargs="?", default=None, help="recording in DATA/lob (default: the latest)")
    q.add_argument("--model", choices=KINDS, default="lightgbm")
    q.add_argument("--horizon", type=float, default=5.0, help="seconds ahead")
    q.add_argument("--name", default=None, help="model name (default: SESSION-MODEL-HORIZONs)")
    q = lsub.add_parser("paper", help="run the strategy over a recording with every order filled on paper")
    q.add_argument("model", help="a model name in DATA/live/models, or a folder")
    q.add_argument("session", nargs="?", default=None,
                   help="a recording (default: the model's own, using its out-of-sample predictions)")
    q.add_argument("--in", dest="where", choices=("lob", "live"), default="lob", help="where the recording is")
    _strategy_args(q)
    q = lsub.add_parser("run", help="trade the exchange live")
    q.add_argument("model", help="a model name in DATA/live/models, or a folder")
    q.add_argument("--minutes", type=float, default=60.0)
    q.add_argument("--client", type=int, default=900, help="client ID on the exchange")
    q.add_argument("--host", default="localhost")
    q.add_argument("--port", type=int, default=9000, help="the exchange's order port")
    q.add_argument("--url", default="ws://localhost:8080/ws", help="the exchange's market data")
    q.add_argument("--api", default="http://localhost:8080", help="the exchange's HTTP API (to name the client)")
    q.add_argument("--ledger", default=None, help="the exchange's ledger file, to reconcile with at the end")
    q.add_argument("--no-dashboard", action="store_true", help="do not write the dashboard file while running")
    _strategy_args(q)
    q = lsub.add_parser("report", help="what a run did: P&L, execution, paper against live, skew, reconciliation")
    q.add_argument("run", nargs="?", default=None, help="a run in DATA/live (default: the latest)")
    q.add_argument("--ledger", default=None, help="the exchange's ledger file (default: the run's)")
    q.add_argument("--out", default=None, help="also write the tables as CSV files into this folder")
    q = lsub.add_parser("demo", help="start the exchange and its bots, trade them for a few minutes, report")
    q.add_argument("--exchange", required=True, help="a clone of low-latency-exchange, built (target/exchange-server.jar)")
    q.add_argument("--minutes", type=float, default=5.0)
    q.add_argument("--model", default=None, help="a model folder (default: models/lightgbm-5s in this repository)")
    q.add_argument("--seed", type=int, default=11, help="the bots' random seed")
    q.add_argument("--no-browser", action="store_true", help="do not open the dashboard in the browser")
    q.add_argument("--keep-journal", action="store_true", help="keep the exchange's journal (64 MB segments)")


def _strategy_args(q) -> None:
    s, r = Strategy(), RiskLimits()
    q.add_argument("--size", type=int, default=s.size, help="shares per entry")
    q.add_argument("--k", type=float, default=s.k, help="enter when the predicted move is k spreads...")
    q.add_argument("--margin", type=float, default=s.margin_bps, help="...plus this many bps")
    q.add_argument("--allowance", type=float, default=s.allowance_bps, help="bps through the touch an order may fill")
    q.add_argument("--exit-tries", type=int, default=s.exit_tries)
    q.add_argument("--no-extend", action="store_true", help="always exit at the horizon")
    q.add_argument("--max-position", type=int, default=r.max_position)
    q.add_argument("--stop-loss", type=float, default=r.stop_loss_bps, help="bps")
    q.add_argument("--max-drawdown", type=float, default=r.max_drawdown / 100, help="in price units (ticks / 100)")
    q.add_argument("--max-loss", type=float, default=r.max_loss / 100, help="in price units (ticks / 100)")
    q.add_argument("--stale-ms", type=float, default=r.stale_ms)


def _strategy(args, horizon_s: float) -> tuple[Strategy, RiskLimits]:
    strategy = Strategy(size=args.size, horizon_s=horizon_s, k=args.k, margin_bps=args.margin,
                        allowance_bps=args.allowance, exit_tries=args.exit_tries, extend=not args.no_extend)
    limits = RiskLimits(max_position=args.max_position, stop_loss_bps=args.stop_loss,
                        max_drawdown=int(round(args.max_drawdown * 100)), max_loss=int(round(args.max_loss * 100)),
                        stale_ms=args.stale_ms)
    return strategy, limits


def _model_folder(data: Path, name: str) -> Path:
    folder = Path(name)
    return folder if (folder / "model.json").exists() else data / "live" / "models" / name


def _latest(store: LobStore) -> str | None:
    sessions = store.sessions()
    return max(sessions, key=lambda s: store.info(s).started_ns) if sessions else None


def run(args: argparse.Namespace) -> int:
    data = Path(args.data)
    if args.action == "train":
        return _train(args, data)
    if args.action == "paper":
        return _paper(args, data)
    if args.action == "run":
        return _run(args, data)
    if args.action == "demo":
        return _demo(args, data)
    return _report(args, data)


# ---------------------------------------------------------------------- demo


def _demo(args, data: Path) -> int:
    from . import demo

    exchange = Path(args.exchange)
    model = Path(args.model) if args.model else demo.MODEL
    found = demo.problems(exchange, model)
    if args.minutes < 1:
        found.append(f"--minutes {args.minutes:g} is too short: the trader spends its first {WARMUP_S:g} s warming "
                     "up, so give it at least 1 minute")
    for problem in found:
        print(problem, file=sys.stderr)
    if found:
        return 2
    return demo.run(demo.plan(exchange, data, args.minutes, model, seed=args.seed, open_browser=not args.no_browser,
                              keep_journal=args.keep_journal))


# ---------------------------------------------------------------------- train


def _train(args, data: Path) -> int:
    store = LobStore(data / "lob")
    name = args.session or _latest(store)
    if name is None or name not in store.sessions():
        print(f"No recording {name or ''} in {store.root}.", file=sys.stderr)
        return 1
    session = store.load(name)
    print(f"Training {args.model} on {name}, {args.horizon:g} s ahead: walk-forward first, then on everything")
    model, experiment, labelled = train(session, args.model, args.horizon)
    folder = data / "live" / "models" / (args.name or f"{name}-{args.model}-{args.horizon:g}s")
    model.save(folder)
    experiment.save(folder / "walk_forward")
    oos = model.info["out_of_sample"]
    print(f"Out of sample: IC {oos['ic']:+.3f} (t {oos['ic_t']:+.1f}), hit rate {oos['hit_rate']:.1%}, "
          f"{oos['rows']:,} rows; calibration: move = {model.intercept:+.2f} + {model.slope:.2f} x prediction (bps)")
    print(f"Final fit on {model.info['trained']['rows']:,} rows; saved to {folder}")
    return 0


# ---------------------------------------------------------------------- paper


def _paper(args, data: Path) -> int:
    folder = _model_folder(data, args.model)
    model = LiveModel.load(folder)
    strategy, limits = _strategy(args, model.info["horizon_s"])
    if args.session is None:
        store = LobStore(data / "lob")
        name = model.info["session"]
        from ..models import Experiment

        walk = Experiment.load(folder / "walk_forward")
        predictor = LookupPredictor(walk.predictions, model.slope, model.intercept)
        what = f"{name}, the model's own recording, with its walk-forward (out-of-sample) predictions"
    else:
        store = LobStore(data / args.where)
        name = args.session
        predictor = ModelPredictor(model)
        what = f"{name} with the final model"
    events: list = []
    trader = paper(store.frames(name), predictor, strategy, limits, log=events.append)
    frames = {k: pd.DataFrame([e for e in events if e["k"] == k]) for k in ("order", "fill")}
    trips = round_trips(frames["fill"], frames["order"])
    print(f"Paper trading on {what}")
    _print_trips(trips, 10 ** (trader.feed.decimals or 2))
    return 0


def _print_trips(trips: pd.DataFrame, scale: int) -> None:
    if trips.empty:
        print("No round trips.")
        return
    print(f"{len(trips):,} round trips, {(trips['pnl'] > 0).mean():.1%} made money; P&L {trips['pnl'].sum() / scale:+,.2f}; "
          f"per trip {trips['pnl_bps'].mean():+.2f} bps = move {trips['gross_bps'].mean():+.2f} "
          f"- entry cost {trips['entry_cost_bps'].mean():.2f} - exit cost {trips['exit_cost_bps'].mean():.2f}")


# ---------------------------------------------------------------------- run


def _name_client(api: str, client: int, name: str) -> None:
    """Shows the trader's name on the exchange's leaderboard (best effort, localhost only)."""
    query = urllib.parse.urlencode({"id": client, "name": name})
    try:
        urllib.request.urlopen(urllib.request.Request(f"{api}/api/participants?{query}", method="POST"), timeout=2)
    except OSError as error:
        print(f"(could not name client {client} on the leaderboard: {error})")


def _run(args, data: Path) -> int:
    from .runner import EventLog, Painter, Pauses, Runner, fine_timer
    from .session import OrderSession

    folder_model = _model_folder(data, args.model)
    model = LiveModel.load(folder_model)
    strategy, limits = _strategy(args, model.info["horizon_s"])
    root = data / "live"
    started = time.time_ns()
    name = session_name(started)
    folder = root / name
    info = {"session": name, "client_id": args.client, "exchange": f"{args.host}:{args.port}", "market_data": args.url,
            "model": {"folder": str(folder_model.resolve()), "kind": model.kind, "label": model.info["model"],
                      "session": model.info["session"], "out_of_sample": model.info["out_of_sample"]},
            "horizon_s": model.info["horizon_s"], "strategy": strategy.as_dict(), "limits": limits.as_dict(),
            "minutes": args.minutes, "ledger": args.ledger, "started_ns": started}
    session = OrderSession(args.host, args.port, args.client)
    try:
        session.connect()
    except OSError as error:
        print(f"Cannot reach the exchange's order port at {args.host}:{args.port}: {error}", file=sys.stderr)
        return 1
    _name_client(args.api, args.client, "quantlab-live")
    log = EventLog(folder / "trader")
    log({"k": "start", **info})
    trader = Trader(ModelPredictor(model), strategy, limits, log=log)
    wind_down_s = model.info["horizon_s"] + 10.0
    dashboard = folder / "dashboard.html"

    def snapshot(final: bool = False) -> tuple:
        """What the dashboard draws, taken on the trading thread: copies of the event lists and of
        the little state it shows (microseconds; drawing it is the painter's work)."""
        current = {**info, "symbols": dict(trader.feed.symbols), "decimals": trader.feed.decimals or 2}
        state = (("HALTED: " + trader.risk.halted if trader.risk.halted else "finished") if final
                 else runner.status().split("  ")[1].strip())
        return {k: list(v) for k, v in log.kept.items()}, current, state, None if final else 5

    def refresh() -> None:
        painter.submit(snapshot())

    runner = Runner(trader, session, ends_at=time.monotonic() + args.minutes * 60, wind_down_s=wind_down_s,
                    refresh=None if args.no_dashboard else refresh, log=log, pauses=Pauses(),
                    painter=None if args.no_dashboard else Painter(lambda job: draw_dashboard(dashboard, *job)))
    painter = runner.painter
    recorder = Recorder(args.url, root, session=name, listener=runner)
    runner.recorder = recorder
    (folder / "run.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"Run {name}: client {args.client} on {args.host}:{args.port}, market data {args.url}, "
          f"{args.minutes:g} minutes; model {model.kind} from {model.info['session']}")
    if not args.no_dashboard:
        print(f"Dashboard (a file, refreshed every 5 s): {dashboard.resolve()}")
    # what is alive now (libraries, the model) lives as long as the run: frozen, a full garbage
    # collection no longer walks it (about 50 ms less each time one runs); and another thread
    # (the painter) holding the interpreter lock gives it up after 1 ms rather than 5. The
    # libraries the run would import later are imported first, so they are frozen too.
    import websockets.sync.client  # noqa: F401

    from .dashboard import render  # noqa: F401  (not "import dashboard": that name is the page's path)

    gc.collect()
    gc.freeze()
    switch = sys.getswitchinterval()
    sys.setswitchinterval(0.001)
    try:
        with fine_timer():
            recorder.run(seconds=args.minutes * 60)
    finally:
        try:
            runner.finish()                            # whatever happened, end flat if the exchange is reachable
        finally:
            sys.setswitchinterval(switch)
            gc.unfreeze()
            if painter is not None:
                painter.close()                        # the drawing in hand finishes first
            runner.housekeeping()                      # and its timing, like the last pauses, is logged
            runner.pauses.close()
            log({"k": "stop", "t": time.time_ns(), "stats": trader.stats, "halted": trader.risk.halted,
                 "stopped": runner.stopped, "cash": trader.cash, "equity": trader.equity(),
                 "positions": {str(s): q.quantity for s, q in trader.positions.items()},
                 "counts": dict(trader.feed.counts), "log_failed": log.failed})
            session.close()
            if not args.no_dashboard:
                try:
                    draw_dashboard(dashboard, *snapshot(final=True))
                except Exception as error:             # noqa: BLE001 - the run is over; report it and go on
                    print(f"The final dashboard could not be drawn: {error!r}")
            log.close()
    ended = time.time_ns()
    info.update({"ended_ns": ended, "symbols": trader.feed.symbols, "decimals": trader.feed.decimals or 2,
                 "stats": trader.stats, "halted": trader.risk.halted, "stopped": runner.stopped,
                 "flat": trader.flat()})
    if args.ledger:
        info["reconcile"] = _reconcile(folder, args.ledger, args.client, started, ended)
    (folder / "run.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    print(runner.status())
    print(f"Finished: {'flat' if trader.flat() else 'NOT FLAT'}; events in {folder / 'trader'}; "
          f"report with: quantlab live report {name}")
    return 0 if trader.flat() else 1


def draw_dashboard(path: Path, kept: dict, info: dict, state: str, refresh_s: int | None) -> None:
    """Writes the dashboard file from a snapshot of the runner's events (under a temporary name,
    then renamed, so a browser never reads half a page)."""
    from .dashboard import render

    view = view_of(tables_of(kept), info, state, refresh_s=refresh_s)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(render(view), encoding="utf-8")
    temporary.replace(path)


def _reconcile(folder: Path, ledger_path: str, client: int, started_ns: int, ended_ns: int) -> dict:
    events = load_events(folder)
    ledger = read_ledger(ledger_path, client, started_ns // 1_000_000 - 1_000, ended_ns // 1_000_000 + 60_000)
    ledger.to_csv(folder / "ledger.csv", index=False)
    result = reconcile(events["fill"], ledger)
    print(f"Ledger: {result['matched']:,} of {result['fills']:,} fills matched exactly; "
          f"{result['mismatched']} differ, {result['only_ours']} missing from the ledger, "
          f"{result['only_ledger']} missing from the trader's log; cash {result['cash_ours']:,} against "
          f"{result['cash_ledger']:,}: {'agree' if result['agree'] else 'DISAGREE'}")
    return result


# ---------------------------------------------------------------------- report


def _report(args, data: Path) -> int:
    from .dashboard import render

    root = data / "live"
    store = LobStore(root)
    name = args.run or _latest(store)
    if name is None or not (root / name / "run.json").exists():
        print(f"No run {name or ''} in {root}.", file=sys.stderr)
        return 1
    folder = root / name
    info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    events = load_events(folder)
    if not len(events["row"]):
        print(f"Run {name} has no feature rows: it ended within the trader's {WARMUP_S:g} s warm-up, so there is "
              "nothing to report.", file=sys.stderr)
        return 1
    model = LiveModel.load(info["model"]["folder"])
    session = store.load(name)
    info.setdefault("symbols", session.symbols)
    tables = analyse(events, info, model, session, data)
    for key, value in tables["summary"].items():
        print(f"{key:>34}: {value}")
    ledger = args.ledger or info.get("ledger")
    if ledger and Path(ledger).exists():
        result = _reconcile(folder, ledger, int(info["client_id"]), int(info["started_ns"]),
                            int(info.get("ended_ns", time.time_ns())))
        tables["summary"]["ledger_agrees"] = result["agree"]
        tables["summary"]["ledger_matched"] = result["matched"]
        tables["summary"]["ledger_mismatched"] = result["mismatched"] + result["only_ours"] + result["only_ledger"]
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        pd.Series(tables["summary"]).to_csv(out / "live_summary.csv", header=["value"])
        for key in ("trips", "orders", "comparison", "equity", "calibration", "edge", "pauses", "lag", "paper_trips"):
            tables[key].to_csv(out / f"live_{key}.csv", index=key == "orders")
    state = "HALTED: " + info["halted"] if info.get("halted") else "finished"
    extra = [("Paper against live", shown_comparison(tables["comparison"]),
              "The same strategy and model: on paper over the training recording (where this machine has "
              "the model's walk-forward record), on paper over this run's recording, and live. Per trip: what "
              "it made, what the mid did, and what getting in and out cost, in basis points of the mid when "
              "it entered.")]
    if len(tables["pauses"]):
        extra.append(("What held the trading thread up", shown_pauses(tables["pauses"]),
                      "Every pause of 10 ms or more on the trading thread, and every garbage collection of 1 ms or "
                      "more (it stops all threads), by cause."))
    view = view_of(events, info, state, extra_tables=extra)
    (folder / "dashboard.html").write_text(render(view), encoding="utf-8")
    print(f"Dashboard: {(folder / 'dashboard.html').resolve()}")
    return 0


def training_record(info: dict, data: Path) -> Path | None:
    """The walk-forward record of a run's model, for paper trading over its training recording: only
    where this machine has both. The model in models/lightgbm-5s comes without its record, even on a
    machine that has its recording."""
    record = Path(info["model"]["folder"]) / "walk_forward"
    if record.exists() and info["model"]["session"] in LobStore(data / "lob").sessions():
        return record
    return None


def analyse(events: dict, info: dict, model: LiveModel, session, data: Path) -> dict:
    """Every number of the report, from a run's events and recording."""
    horizon = float(info["horizon_s"])
    scale = 10 ** session.decimals
    strategy = Strategy(**info["strategy"])
    limits = RiskLimits(**info["limits"])
    rows = events["row"]
    trips = round_trips(events["fill"], events["order"])
    orders = execution(events["order"], events["fill"], events["sent"], events["ack"])

    # did the model still predict? Live predictions against the moves that followed, as in Stage 5
    replayed = replay(session)
    check = skew(rows, replayed, session.symbols)
    labels = dataset(replayed, horizon).frame[["label"]]
    from .report import features_of

    live_features = features_of(rows, session.symbols)
    predictions = pd.Series(rows["p"].to_numpy(dtype=float), index=live_features.index)
    scores = evaluate.score(predictions, labels, horizon)
    edge = evaluate.edge_vs_spread(predictions, labels, live_features["spread_bps"])
    common = live_features.index.intersection(replayed.index)
    offline = model.predict(replayed.loc[common, FEATURES].to_numpy(dtype=float))
    prediction_gap = float(np.max(np.abs(offline - predictions.loc[common].to_numpy()))) if len(common) else np.nan

    # the same strategy on paper: over the training recording (out-of-sample predictions, where this
    # machine has them) and over this run's
    from ..models import Experiment

    paper_rows = []
    runs = [("paper, this run's recording", LobStore(data / "live").frames(session.name), ModelPredictor(model))]
    record = training_record(info, data)
    if record is not None:
        walk = Experiment.load(record)
        training = LobStore(data / "lob").frames(info["model"]["session"])
        runs.insert(0, ("paper, training recording (out of sample)", training,
                        LookupPredictor(walk.predictions, model.slope, model.intercept)))
    for label, frames, predictor in runs:
        log: list = []
        paper(frames, predictor, strategy, limits, log=log.append)
        found = round_trips(pd.DataFrame([e for e in log if e["k"] == "fill"]),
                            pd.DataFrame([e for e in log if e["k"] == "order"]))
        paper_rows.append(_trip_summary(label, found, scale))
        paper_trips = found                                   # the last: on paper over this run's recording
    paper_rows.append(_trip_summary("live", trips, scale))
    comparison = pd.DataFrame(paper_rows)
    timings, pauses = timing(rows, events["pause"], events["refresh"])

    if len(orders):
        orders["feed_quiet_ms"] = feed_quiet(orders, rows)
    slow = orders[orders["ack_us"] > 50_000] if "ack_us" in orders else orders.iloc[0:0]
    entries = orders[orders["why"] == "enter"] if len(orders) else orders
    exits = orders[orders["why"] != "enter"] if len(orders) else orders
    stop = events["stop"].iloc[-1] if not events["stop"].empty else {}
    equity = events["equity"][["t", "cash", "equity"]].copy() if not events["equity"].empty else pd.DataFrame()
    summary = {
        "session": session.name, "minutes": round((session.end_ns - session.start_ns) / 60e9, 1),
        "frames": len(session.frames), "rows": int(len(rows)),
        "live_ic": round(scores["ic"], 4), "live_ic_t": round(scores["ic_t"], 2), "live_hit_rate": round(scores["hit_rate"], 4),
        "training_ic": round(model.info["out_of_sample"]["ic"], 4),
        "orders": int(len(orders)), "entries_sent": int(len(entries)),
        "entries_filled": int((entries["filled"] > 0).sum()) if len(entries) else 0,
        "entry_fill_rate": round(float((entries["filled"] > 0).mean()), 4) if len(entries) else np.nan,
        "exit_orders": int(len(exits)), "exit_fill_rate": round(float((exits["filled"] == exits["quantity"]).mean()), 4)
        if len(exits) else np.nan,
        "round_trips": int(len(trips)), "pnl": round(float(trips["pnl"].sum()) / scale, 2) if len(trips) else 0.0,
        "pnl_bps_per_trip": round(float(trips["pnl_bps"].mean()), 3) if len(trips) else np.nan,
        "hit_rate_trips": round(float((trips["pnl"] > 0).mean()), 4) if len(trips) else np.nan,
        "gross_bps_per_trip": round(float(trips["gross_bps"].mean()), 3) if len(trips) else np.nan,
        "entry_cost_bps": round(float(trips["entry_cost_bps"].mean()), 3) if len(trips) else np.nan,
        "exit_cost_bps": round(float(trips["exit_cost_bps"].mean()), 3) if len(trips) else np.nan,
        "entry_slippage_bps": round(float(entries["slippage_bps"].mean()), 3) if len(entries) else np.nan,
        "ack_us_median": round(float(orders["ack_us"].median()), 1) if "ack_us" in orders else np.nan,
        "ack_us_p99": round(float(orders["ack_us"].quantile(0.99)), 1) if "ack_us" in orders else np.nan,
        "fill_us_median": round(float(orders["fill_us"].median()), 1) if "fill_us" in orders else np.nan,
        "grid_to_send_ms_median": round(float(orders["grid_to_send_ms"].median()), 2) if "grid_to_send_ms" in orders else np.nan,
        "grid_to_send_ms_p99": round(float(orders["grid_to_send_ms"].quantile(0.99)), 2) if "grid_to_send_ms" in orders else np.nan,
        "acks_over_50ms": int(len(slow)),
        "acks_over_50ms_with_quiet_feed": int((slow["feed_quiet_ms"] >= 0.5 * slow["ack_us"] / 1e3).sum())
        if len(slow) else 0,
        "risk_events": int(len(events["risk"])), "halted": info.get("halted"),
        "skew_values_compared": check["values_compared"], "skew_values_different": check["values_different"],
        "skew_rows_only_live": check["rows_only_live"], "skew_rows_only_replayed": check["rows_only_replayed"],
        "prediction_max_difference": prediction_gap, "event_stretches_lost": int(events["lost"]["stretches"].iloc[0]),
        **timings,
    }
    return {"summary": summary, "trips": trips, "orders": orders, "comparison": comparison, "equity": equity,
            "calibration": calibration(rows, horizon), "edge": edge, "skew": check, "pauses": pauses,
            "lag": lag_curve(rows), "paper_trips": paper_trips}


def _trip_summary(label: str, trips: pd.DataFrame, scale: int) -> dict:
    if trips.empty:
        return {"run": label, "round_trips": 0}
    return {"run": label, "round_trips": len(trips), "pnl": trips["pnl"].sum() / scale,
            "pnl_bps": trips["pnl_bps"].mean(), "hit_rate": (trips["pnl"] > 0).mean(),
            "gross_bps": trips["gross_bps"].mean(), "entry_cost_bps": trips["entry_cost_bps"].mean(),
            "exit_cost_bps": trips["exit_cost_bps"].mean(), "held_s": trips["held_s"].mean()}
