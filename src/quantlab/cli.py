"""Command line.

    quantlab fetch AAPL MSFT SPY --start 2005-01-01      download and store
    quantlab update                                      bring every stored symbol up to today
    quantlab info                                        what is stored
    quantlab quality                                     data-quality report
    quantlab sql "SELECT symbol, count(*) FROM bars GROUP BY 1"

    quantlab features list                               the feature library
    quantlab features ic --label demeaned --horizon 21   how predictive each feature has been
    quantlab features build --label triple_barrier       save a training dataset
    quantlab features audit                              prove no feature uses future data

    quantlab backtest hold SPY                           buy and hold, with every cost
    quantlab backtest equal --every 21                   equal weights, rebalanced monthly
    quantlab backtest rank mom_12_1 --top 6              long the top names by a feature
    quantlab backtest sweep                              80 variants, each with its deflated Sharpe

    quantlab model train lightgbm                        walk-forward training, scores, backtest, MLflow
    quantlab model validate lightgbm                     four validation schemes side by side
    quantlab model runs                                  every tracked run (the ledger of trials)

    quantlab lob record --seconds 3600                   record the exchange's order books
    quantlab lob quality                                 what the feed got wrong, what was missed
    quantlab lob ic                                      order-book features' IC, 1 to 30 seconds ahead
    quantlab lob train lightgbm                          walk-forward on order books, in MLflow

    quantlab live train --model lightgbm                 the order-book model, calibrated for trading
    quantlab live paper MODEL                            the strategy on a recording, filled on paper
    quantlab live run MODEL --minutes 60                 trade the exchange live, with risk limits
    quantlab live report                                 P&L, execution, paper against live, ledger check
    quantlab live demo --exchange PATH                   the exchange, its bots and the trader, 5 minutes

``--data DIR`` (or the ``QUANTLAB_DATA`` environment variable) picks the store; the default is
``./data``. ``--source synthetic`` uses generated data, no network needed.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd

from . import dataset, evaluate
from .backtest import Backtest, BuyAndHold, CostModel, DataFeed, EqualWeight, RankStrategy, sweep
from .backtest.metrics import deflated_sharpe, expected_max_sharpe
from .data import quality
from .data.catalog import Catalog
from .data.loader import Loader
from .data.sources import SyntheticSource
from .data.store import ParquetStore
from .data.yahoo import YahooSource
from .features import default_features, load_panel, lookback_audit, truncation_audit
from .features.audit import default_cuts
from .labels import KINDS, LabelSpec
from .live import commands as live_commands
from .lob import commands as lob_commands
from .models import MODELS, PurgedKFold, ShuffledKFold, WalkForward, cross_validate, walk_forward

#: A default research universe: liquid large caps across sectors, plus the S&P 500 ETF as benchmark.
DEFAULT_UNIVERSE = [
    "SPY", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "JPM", "BAC", "XOM", "CVX", "JNJ", "PFE",
    "PG", "KO", "WMT", "HD", "DIS", "INTC", "CSCO", "ORCL", "IBM", "CAT", "BA", "MMM",
]


#: Features the backtest sweep ranks on by default: momentum, reversal, trend and risk.
SWEEP_SIGNALS = ["ret_5", "ret_21", "ret_63", "mom_12_1", "dist_high_252", "ma_cross_50_200", "zscore_20",
                 "vol_63", "beta_63", "idio_vol_63"]


def _source(name: str):
    return SyntheticSource() if name == "synthetic" else YahooSource()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quantlab", description="ML trading research platform")
    parser.add_argument("--data", default=os.environ.get("QUANTLAB_DATA", "data"), help="store directory")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="download symbols and store them")
    p.add_argument("symbols", nargs="*", help=f"default: {len(DEFAULT_UNIVERSE) - 1} large caps and SPY")
    p.add_argument("--start", default="2000-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--source", choices=["yahoo", "synthetic"], default="yahoo")

    p = sub.add_parser("update", help="bring stored symbols up to date")
    p.add_argument("symbols", nargs="*")
    p.add_argument("--source", choices=["yahoo", "synthetic"], default="yahoo")

    sub.add_parser("info", help="what is stored")

    p = sub.add_parser("quality", help="data-quality report")
    p.add_argument("--jump", type=float, default=0.4, help="flag adjusted daily moves above this (0.4 = 40%%)")
    p.add_argument("--details", action="store_true", help="list every issue, not just counts")

    p = sub.add_parser("sql", help="run a SQL query against the store")
    p.add_argument("query")

    p = sub.add_parser("features", help="features, labels and training datasets")
    fsub = p.add_subparsers(dest="action", required=True)
    fsub.add_parser("list", help="every feature with its group and lookback")
    for name, text in [("ic", "information coefficient of every feature"),
                       ("build", "build a training dataset and save it as Parquet"),
                       ("audit", "check that no feature uses data from the future")]:
        q = fsub.add_parser(name, help=text)
        q.add_argument("--benchmark", default="SPY", help="market benchmark ('none' drops market features)")
        q.add_argument("--as-of", default=None, help="use the data as it was known at this UTC time")
        if name == "audit":
            q.add_argument("--cuts", type=int, default=8, help="history cut points to test")
            q.add_argument("--samples", type=int, default=10, help="bars per symbol for the lookback check")
            continue
        q.add_argument("--label", choices=KINDS, default="demeaned")
        q.add_argument("--horizon", type=int, default=21, help="bars from entry to exit")
        q.add_argument("--upper", type=float, default=1.0, help="triple barrier: profit-take in volatilities")
        q.add_argument("--lower", type=float, default=1.0, help="triple barrier: stop-loss in volatilities")
        q.add_argument("--vol-window", type=int, default=21, help="triple barrier: volatility lookback")
        q.add_argument("--start", default=None, help="first decision date")
        q.add_argument("--end", default=None, help="last decision date")
        if name == "ic":
            q.add_argument("--csv", default=None, help="also write the table here")
        else:
            q.add_argument("--out", default=None, help="default: DATA/datasets/LABEL-FINGERPRINT.parquet")

    p = sub.add_parser("backtest", help="simulate a strategy with realistic costs, or sweep many")
    bsub = p.add_subparsers(dest="strategy", required=True)
    hold = bsub.add_parser("hold", help="buy and hold (default: the benchmark)")
    hold.add_argument("symbols", nargs="*")
    equal = bsub.add_parser("equal", help="equal weights in every stock, rebalanced every N sessions")
    equal.add_argument("--every", type=int, default=21)
    rank = bsub.add_parser("rank", help="long the top names by a feature (and short the bottom ones)")
    rank.add_argument("signal", help="a feature name (see 'quantlab features list')")
    rank.add_argument("--top", type=int, default=6)
    rank.add_argument("--bottom", type=int, default=0, help="names to short (0: long only)")
    rank.add_argument("--every", type=int, default=21, help="sessions between rebalances")
    rank.add_argument("--low", action="store_true", help="buy the lowest values instead (reversal, low risk)")
    grid = bsub.add_parser("sweep", help="rank strategies over many settings, with deflated Sharpe ratios")
    grid.add_argument("--signals", default=",".join(SWEEP_SIGNALS), help="comma-separated features")
    grid.add_argument("--every", default="5,21", help="comma-separated rebalance periods")
    grid.add_argument("--top", type=int, default=6, help="names per side")
    grid.add_argument("--csv", default=None, help="also write the full table here")
    for q in (hold, equal, rank, grid):
        q.add_argument("--capital", type=float, default=1_000_000)
        q.add_argument("--costs", choices=["default", "free"], default="default")
        q.add_argument("--delay", type=int, default=0, help="extra sessions between decision and fill")
        q.add_argument("--participation", type=float, default=0.05,
                       help="largest fill as a fraction of average daily dollar volume (0: no cap)")
        q.add_argument("--start", default=None, help="first session")
        q.add_argument("--end", default=None, help="last session")
        q.add_argument("--benchmark", default="SPY")
        q.add_argument("--as-of", default=None, help="use the data as it was known at this UTC time")
        if q is not grid:
            q.add_argument("--save", default=None, help="write the result to this directory")

    p = sub.add_parser("model", help="train models walk-forward, compare validation schemes, list tracked runs")
    msub = p.add_subparsers(dest="action", required=True)
    train = msub.add_parser("train", help="walk-forward training, out-of-sample scores and a backtest, in MLflow")
    validate = msub.add_parser("validate", help="the same model under four validation schemes, to see the leak")
    runs = msub.add_parser("runs", help="every tracked run with its scores")
    for q in (train, validate):
        q.add_argument("model", choices=list(MODELS))
        q.add_argument("--label", choices=KINDS, default="demeaned")
        q.add_argument("--horizon", type=int, default=21, help="bars from entry to exit")
        q.add_argument("--every", type=int, default=252, help="sessions between retrains")
        q.add_argument("--min-train", type=int, default=1260, help="sessions of history before the first prediction")
        q.add_argument("--window", type=int, default=None, help="train on the last N sessions only (default: all)")
        q.add_argument("--stride", type=int, default=1, help="train on every Nth date (labels overlap anyway)")
        q.add_argument("--top", type=int, default=6, help="names to buy")
        q.add_argument("--bottom", type=int, default=0 if q is train else 6, help="names to short (0: long only)")
        q.add_argument("--rebalance", type=int, default=21, help="sessions between rebalances")
        q.add_argument("--capital", type=float, default=1_000_000)
        q.add_argument("--costs", choices=["default", "free"], default="default")
        q.add_argument("--benchmark", default="SPY", help="market benchmark ('none' drops market features)")
        q.add_argument("--as-of", default=None, help="use the data as it was known at this UTC time")
    train.add_argument("--save", default=None, help="also write the experiment to this directory")
    train.add_argument("--no-track", action="store_true", help="do not record the run in MLflow")
    validate.add_argument("--folds", type=int, default=5)
    validate.add_argument("--embargo", type=int, default=None, help="sessions after each test fold (default: horizon)")
    for q in (train, runs):
        q.add_argument("--experiment", default="quantlab", help="MLflow experiment (one per data set and period)")
    lob_commands.add_parser(sub)
    live_commands.add_parser(sub)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    if args.command == "lob":
        return lob_commands.run(args)
    if args.command == "live":
        return live_commands.run(args)
    store = ParquetStore(args.data)

    if args.command in ("fetch", "update"):
        loader = Loader(store, _source(args.source))
        if args.command == "fetch":
            results = loader.fetch(args.symbols or DEFAULT_UNIVERSE, args.start, args.end)
        else:
            results = loader.update(args.symbols or None)
        for r in results:
            print(f"{r.symbol:8} {r.bars_new:6} new  {r.bars_revised:4} revised  {r.bars_deleted:3} deleted bars"
                  f"   {r.actions_new:4} new actions")
        return 0

    with Catalog(args.data) as cat:
        if args.command == "info":
            print(cat.sql("""
                SELECT b.symbol, count(*) AS bars, min(date) AS first, max(date) AS last,
                       (SELECT count(*) FROM actions a WHERE a.symbol = b.symbol AND kind = 'split') AS splits,
                       (SELECT count(*) FROM actions a WHERE a.symbol = b.symbol AND kind = 'dividend') AS dividends,
                       (SELECT count(DISTINCT ingested_at) FROM bars_history h WHERE h.symbol = b.symbol) AS versions
                FROM bars b GROUP BY b.symbol ORDER BY b.symbol
            """).to_string(index=False))
        elif args.command == "quality":
            issues = quality.report(cat, jump=args.jump)
            if issues.empty:
                print("No data-quality issues found.")
            else:
                print((issues if args.details else quality.summary(issues)).to_string(index=False))
        elif args.command == "sql":
            print(cat.sql(args.query).to_string(index=False))
        elif args.command == "features":
            return _features(args, cat)
        elif args.command == "backtest":
            return _backtest(args, cat)
        elif args.command == "model":
            return _model(args, cat)
    return 0


def _panel(cat: Catalog, as_of: str | None) -> tuple[pd.DataFrame, pd.Timestamp]:
    # the store is append-only, so the data as of this moment can always be rebuilt exactly
    when = pd.Timestamp(as_of) if as_of else pd.Timestamp.now(tz="UTC")
    when = when.tz_localize("UTC") if when.tz is None else when
    return load_panel(cat, as_of=when), when


def _feature_set(panel: pd.DataFrame, benchmark: str | None):
    """The default features, without the market ones when there is no benchmark; None (with a
    message) if the benchmark is missing from the store."""
    features = default_features()
    if benchmark is None:
        return features.subset([f.name for f in features.features if not f.needs_market]
                               + [c.name for c in features.cross_sectional])
    if benchmark not in set(panel["symbol"]):
        print(f"Benchmark {benchmark} is not in the store: fetch it, or pass --benchmark none.", file=sys.stderr)
        return None
    return features


def _features(args: argparse.Namespace, cat: Catalog) -> int:
    features = default_features()
    if args.action == "list":
        print(features.describe().to_string(index=False))
        print(f"\n{len(features.names)} features, fingerprint {features.fingerprint}, "
              f"live buffer {features.lookback} bars per symbol")
        return 0

    benchmark = None if args.benchmark.lower() == "none" else args.benchmark
    panel, as_of = _panel(cat, args.as_of)
    if panel.empty:
        print(f"No data as of {as_of}: run 'quantlab fetch' first.", file=sys.stderr)
        return 1
    if benchmark is None:
        features = features.subset([f.name for f in features.features if not f.needs_market]
                                   + [c.name for c in features.cross_sectional])
    elif benchmark not in set(panel["symbol"]):
        print(f"Benchmark {benchmark} is not in the store: fetch it, or pass --benchmark none.", file=sys.stderr)
        return 1

    if args.action == "audit":
        cuts = default_cuts(panel, args.cuts)
        trunc = truncation_audit(features, panel, cuts, benchmark=benchmark)
        look = lookback_audit(features, panel, benchmark=benchmark, samples=args.samples)
        leaks = trunc[trunc["changed"] > 0]
        loose = look[~(look["sufficient"] & look["exact"])]
        print(f"Truncation: {len(features.names)} features x {len(cuts)} cuts, "
              f"{int(trunc['values_checked'].sum()):,} values compared, {int(trunc['changed'].sum())} changed")
        print(f"Lookback:   {len(look)} features, {int(look['tested'].sum()):,} recomputations from "
              f"exactly the declared lookback, {len(loose)} failed")
        if not leaks.empty:
            print("\nFeatures that changed when the future was removed:\n" + leaks.to_string(index=False))
        if not loose.empty:
            print("\nFeatures whose declared lookback is wrong:\n" + loose.to_string(index=False))
        return 1 if len(leaks) or len(loose) else 0

    label = LabelSpec(args.label, args.horizon, args.upper, args.lower, args.vol_window)
    built = dataset.build(panel, features, label, benchmark=benchmark, start=args.start, end=args.end,
                          info={"data_as_of": as_of.isoformat()})
    if len(built) == 0:
        print("No rows: the history is too short for the features' warm-up.", file=sys.stderr)
        return 1
    symbols = built.frame.index.get_level_values("symbol").nunique()
    print(f"{len(built):,} rows ({symbols} symbols, {built.info['start']} to {built.info['end']}), "
          f"{len(built.features)} features, label {label.name}, fingerprint {built.info['fingerprint']}")
    if args.action == "ic":
        table = evaluate.ic_summary(built.frame, built.features, label.horizon)
        print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        if args.csv:
            table.to_csv(args.csv, index=False)
    else:
        out = Path(args.out) if args.out else Path(args.data) / "datasets" / f"{label.name}-{built.info['fingerprint']}.parquet"
        print(f"Saved to {built.save(out)}")
    return 0


_PERCENT = {"total_return", "cagr", "volatility", "max_drawdown", "costs_per_year", "alpha", "positive_days"}


def _format(name: str, value) -> str:
    if isinstance(value, float):
        return f"{value:.2%}" if name in _PERCENT else f"{value:.3f}"
    return str(value)


def _backtest(args: argparse.Namespace, cat: Catalog) -> int:
    panel, as_of = _panel(cat, args.as_of)
    if panel.empty:
        print(f"No data as of {as_of}: run 'quantlab fetch' first.", file=sys.stderr)
        return 1
    symbols = set(panel["symbol"])
    benchmark = None if args.benchmark.lower() == "none" else args.benchmark
    if benchmark is not None and benchmark not in symbols:
        print(f"Benchmark {benchmark} is not in the store: fetch it, or pass --benchmark none.", file=sys.stderr)
        return 1
    exclude = (benchmark,) if benchmark else ()
    settings = dict(costs=CostModel() if args.costs == "default" else CostModel.free(), capital=args.capital,
                    delay=args.delay, participation=args.participation or None, start=args.start,
                    end=args.end, benchmark=benchmark)
    signals = None
    if args.strategy in ("rank", "sweep"):
        wanted = [args.signal] if args.strategy == "rank" else [s.strip() for s in args.signals.split(",") if s.strip()]
        features = default_features()
        if benchmark is None:
            features = features.subset([f.name for f in features.features if not f.needs_market]
                                       + [c.name for c in features.cross_sectional])
        unknown = [w for w in wanted if w not in features.names]
        if unknown:
            print(f"Unknown feature {', '.join(unknown)} (market features need a benchmark): "
                  "see 'quantlab features list'.", file=sys.stderr)
            return 1
        signals = features.compute(panel, benchmark=benchmark)[wanted]

    if args.strategy == "sweep":
        everys = [int(e) for e in args.every.split(",")]
        strategies = [RankStrategy(signal, top=args.top, bottom=bottom, every=every, low=low, exclude=exclude)
                      for signal in wanted for every in everys for low in (False, True)
                      for bottom in (0, args.top)]
        table = sweep(DataFeed(panel), strategies, signals=signals, **settings)
        if args.csv:
            table.to_csv(args.csv)
        ranked = table.sort_values("sharpe", ascending=False)
        columns = ["sharpe", "sharpe_before_costs", "cagr", "max_drawdown", "turnover", "probabilistic_sharpe",
                   "deflated_sharpe"]
        print(ranked[columns].head(15).to_string(float_format=lambda v: f"{v:.3f}"))
        best = ranked.iloc[0]
        print(f"\n{len(table)} strategies tried. The best Sharpe ratio, {best['sharpe']:.2f}, has a "
              f"probabilistic Sharpe of {best['probabilistic_sharpe']:.3f}, but a deflated Sharpe of "
              f"{best['deflated_sharpe']:.3f} once all {len(table)} trials are counted (0.95 is the usual bar).")
        return 0

    if args.strategy == "hold":
        strategy = BuyAndHold(args.symbols or [benchmark or "SPY"])
        missing = [s for s in strategy.symbols if s not in symbols]
        if missing:
            print(f"{', '.join(missing)} not in the store.", file=sys.stderr)
            return 1
    elif args.strategy == "equal":
        strategy = EqualWeight(every=args.every, exclude=exclude)
    else:
        strategy = RankStrategy(args.signal, top=args.top, bottom=args.bottom, every=args.every, low=args.low,
                                exclude=exclude)
    result = Backtest(panel, strategy, signals=signals, **settings).run()
    metrics = result.metrics()
    print(f"{strategy.name}: {metrics['start']} to {metrics['end']}, ${args.capital:,.0f}, "
          f"{len(result.trades):,} fills")
    for name, value in metrics.items():
        if name not in ("start", "end"):
            print(f"  {name:24} {_format(name, value)}")
    if args.save:
        print(f"Saved to {result.save(args.save)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


def _tracker(args: argparse.Namespace):
    from .models.tracking import Tracker

    return Tracker(Path(args.data) / "mlflow", args.experiment)


def _model(args: argparse.Namespace, cat: Catalog) -> int:
    if args.action == "runs":
        runs = _tracker(args).runs()
        if runs.empty:
            print("No tracked runs yet: try 'quantlab model train ridge'.")
            return 0
        columns = [c for c in ("run", "started", "ic", "ic_t", "sharpe", "sharpe_before_costs", "cagr", "max_drawdown")
                   if c in runs]
        table = runs[columns].copy()
        table["started"] = table["started"].dt.strftime("%Y-%m-%d %H:%M")
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        sharpes = runs["sharpe"].dropna() / 252 ** 0.5 if "sharpe" in runs else pd.Series(dtype=float)
        if len(sharpes) > 1:
            luck = expected_max_sharpe(len(sharpes), float(sharpes.var(ddof=1))) * 252 ** 0.5
            print(f"\n{len(sharpes)} trials. With Sharpe ratios this spread out, the best of {len(sharpes)} "
                  f"strategies with no skill would be expected to reach {luck:.2f}.")
        return 0

    panel, as_of = _panel(cat, args.as_of)
    if panel.empty:
        print(f"No data as of {as_of}: run 'quantlab fetch' first.", file=sys.stderr)
        return 1
    benchmark = None if args.benchmark.lower() == "none" else args.benchmark
    features = _feature_set(panel, benchmark)
    if features is None:
        return 1
    computed = features.compute(panel, benchmark=benchmark)
    label = LabelSpec(args.label, args.horizon)
    data = dataset.build(panel, features, label, benchmark=benchmark, info={"data_as_of": as_of.isoformat()},
                         features=computed)
    if len(data) == 0:
        print("No rows: the history is too short for the features' warm-up.", file=sys.stderr)
        return 1
    model = MODELS[args.model]()
    walk = WalkForward(every=args.every, min_train=args.min_train, window=args.window)
    exclude = (benchmark,) if benchmark else ()
    settings = dict(costs=CostModel() if args.costs == "default" else CostModel.free(), capital=args.capital,
                    benchmark=benchmark)

    def backtest(experiment, start, end=None):
        strategy = RankStrategy("prediction", top=args.top, bottom=args.bottom, every=args.rebalance, exclude=exclude)
        return Backtest(panel, strategy, signals=experiment.signals(), start=start, end=end, **settings).run()

    if args.action == "validate":
        embargo = args.horizon if args.embargo is None else args.embargo
        schemes = [("shuffled k-fold", ShuffledKFold(args.folds)),
                   ("k-fold by date", PurgedKFold(args.folds, purge=False)),
                   ("purged k-fold", PurgedKFold(args.folds, embargo=embargo)),
                   ("walk-forward", walk)]
        try:
            runs = {name: walk_forward(model, data, splitter, features=computed, stride=args.stride)
                    if isinstance(splitter, WalkForward) else cross_validate(model, data, splitter, features=computed)
                    for name, splitter in schemes}
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
        start, end = runs["walk-forward"].info["first_prediction"], data.info["end"]
        rows = []
        for name, experiment in runs.items():
            scores = experiment.score(data.frame["label"], label.horizon)
            metrics = backtest(experiment, start, end).metrics()
            rows.append({"scheme": name, "ic": scores["ic"], "ic_t": scores["ic_t"], "sharpe": metrics["sharpe"],
                         "before_costs": metrics["sharpe_before_costs"], "cagr": metrics["cagr"]})
        side = f"top {args.top} long" + (f", bottom {args.bottom} short" if args.bottom else "")
        print(f"{model.label}, label {label.name}; backtests from {start} to {end}, {side}, "
              f"rebalanced every {args.rebalance} sessions")
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print("\nOnly walk-forward trains strictly on the past. The k-fold schemes score each row with a model that "
              "saw later data, and shuffled k-fold also trains on rows whose labels overlap the ones it is tested on.")
        return 0

    try:
        experiment = walk_forward(model, data, walk, features=computed, stride=args.stride)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    scores = experiment.score(data.frame["label"], label.horizon)
    result = backtest(experiment, experiment.info["first_prediction"])
    metrics = result.metrics()
    info = experiment.info
    print(f"{model.label}\n{info['folds']} folds, retrained every {args.every} sessions; out-of-sample predictions "
          f"from {info['first_prediction']} to {info['last_prediction']}")
    print(f"Information coefficient {scores['ic']:+.4f} (Newey-West t {scores['ic_t']:+.2f}), positive in "
          f"{scores['ic_positive_years']:.0%} of years; top minus bottom quartile {scores['quartile_spread']:+.2%} "
          f"per {label.horizon} sessions")
    side = f"top {args.top} long" + (f", bottom {args.bottom} short" if args.bottom else "")
    print(f"Backtest, {side}, rebalanced every {args.rebalance} sessions, ${args.capital:,.0f}:")
    for name in ("cagr", "sharpe", "sharpe_before_costs", "max_drawdown", "turnover", "costs_per_year", "beta"):
        print(f"  {name:24} {_format(name, metrics[name])}")
    if not experiment.importance.empty:
        top = experiment.importance.mean().sort_values(ascending=False).head(5)
        print("Inputs that drove the predictions most: " + ", ".join(top.index))
    if args.save:
        print(f"Saved to {experiment.save(args.save)}")
    if args.no_track:
        return 0
    tracker = _tracker(args)
    numeric = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
    params = {"model": model.name, **{f"model.{k}": v for k, v in model.params().items()},
              "label": label.name, "fingerprint": data.info["fingerprint"], "data_as_of": as_of.isoformat(),
              "walk_forward": {"every": args.every, "min_train": args.min_train, "window": args.window,
                               "stride": args.stride},
              "backtest": {"top": args.top, "bottom": args.bottom, "rebalance": args.rebalance,
                           "capital": args.capital, "costs": args.costs, "start": info["first_prediction"]},
              "inputs": info["inputs"]}
    run_id = tracker.log(model.label, params, {**scores, **numeric},
                         tables={"predictions": experiment.predictions, "folds": experiment.folds,
                                 "returns": result.returns.rename("return")})
    trials = tracker.trial_sharpes()
    print(f"Deflated Sharpe ratio {deflated_sharpe(result.returns, trials):.3f}, counting all {len(trials)} runs in "
          f"MLflow experiment '{args.experiment}' (run {run_id[:8]}, store {tracker.uri})")
    return 0
