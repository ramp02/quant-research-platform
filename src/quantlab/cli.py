"""Command line.

    quantlab fetch AAPL MSFT SPY --start 2005-01-01      download and store
    quantlab update                                      bring every stored symbol up to today
    quantlab info                                        what is stored
    quantlab quality                                     data-quality report
    quantlab sql "SELECT symbol, count(*) FROM bars GROUP BY 1"

``--data DIR`` (or the ``QUANTLAB_DATA`` environment variable) picks the store; the default is
``./data``. ``--source synthetic`` uses generated data, no network needed.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import pandas as pd

from .data import quality
from .data.catalog import Catalog
from .data.loader import Loader
from .data.sources import SyntheticSource
from .data.store import ParquetStore
from .data.yahoo import YahooSource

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
    return 0


if __name__ == "__main__":
    sys.exit(main())
