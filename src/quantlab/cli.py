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
from .data import quality
from .data.catalog import Catalog
from .data.loader import Loader
from .data.sources import SyntheticSource
from .data.store import ParquetStore
from .data.yahoo import YahooSource
from .features import default_features, load_panel, lookback_audit, truncation_audit
from .features.audit import default_cuts
from .labels import KINDS, LabelSpec

#: A default research universe: liquid large caps across sectors, plus the S&P 500 ETF as benchmark.
DEFAULT_UNIVERSE = [
    "SPY", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "JPM", "BAC", "XOM", "CVX", "JNJ", "PFE",
    "PG", "KO", "WMT", "HD", "DIS", "INTC", "CSCO", "ORCL", "IBM", "CAT", "BA", "MMM",
]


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

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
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
    return 0


def _features(args: argparse.Namespace, cat: Catalog) -> int:
    features = default_features()
    if args.action == "list":
        print(features.describe().to_string(index=False))
        print(f"\n{len(features.names)} features, fingerprint {features.fingerprint}, "
              f"live buffer {features.lookback} bars per symbol")
        return 0

    benchmark = None if args.benchmark.lower() == "none" else args.benchmark
    # the store is append-only, so the data as of this moment can always be rebuilt exactly
    as_of = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp.now(tz="UTC")
    as_of = as_of.tz_localize("UTC") if as_of.tz is None else as_of
    panel = load_panel(cat, as_of=as_of)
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


if __name__ == "__main__":
    sys.exit(main())
