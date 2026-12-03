"""Runs the Stage 3 backtests on stored data and writes the tables the README quotes.

    .venv/Scripts/python scripts/backtest_study.py --data DATA_DIR

Writes, under ``docs/``: ``backtests.csv`` (headline strategies, latency and cost variants),
``backtest_capacity.csv`` (one strategy at growing capital), ``backtest_sweep.csv`` (80 variants
with deflated Sharpe ratios) and ``backtest_equity.csv`` (month-end equity curves for the chart).
Then ``python scripts/plot_backtests.py docs`` draws the charts.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from quantlab.backtest import Backtest, BuyAndHold, CostModel, DataFeed, EqualWeight, RankStrategy, Signals, sweep
from quantlab.cli import SWEEP_SIGNALS
from quantlab.data.catalog import Catalog
from quantlab.features import default_features, load_panel

START = "2001-01-02"
COLUMNS = ["cagr", "volatility", "sharpe", "sharpe_before_costs", "max_drawdown", "turnover", "costs_per_year",
           "beta", "alpha", "probabilistic_sharpe"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="docs")
    args = parser.parse_args()
    out = Path(args.out)
    began = time.perf_counter()

    with Catalog(args.data) as cat:
        panel = load_panel(cat)
    feed = DataFeed(panel)
    signals = Signals(default_features().compute(panel, benchmark="SPY"), feed)
    print(f"{len(feed.symbols)} symbols, {feed.sessions[0].date()} to {feed.sessions[-1].date()}, "
          f"ready in {time.perf_counter() - began:.0f}s")

    def run(strategy, **settings):
        return Backtest(feed, strategy, signals=signals, start=START, **settings).run()

    momentum = RankStrategy("mom_12_1", top=6, every=21)
    reversal = RankStrategy("ret_5", top=6, bottom=6, every=5, low=True)
    runs = {
        "SPY buy and hold": run(BuyAndHold("SPY")),
        "Equal weight, 24 stocks, monthly": run(EqualWeight(every=21)),
        "Momentum (mom_12_1), top 6, monthly": run(momentum),
        "Momentum, orders 1 day late": run(momentum, delay=1),
        "Momentum, orders 5 days late": run(momentum, delay=5),
        "Weekly reversal (ret_5), 6 long / 6 short": run(reversal),
        "Weekly reversal, no costs": run(reversal, costs=CostModel.free()),
        "Weekly reversal, orders 1 day late": run(reversal, delay=1),
    }
    table = pd.DataFrame({name: r.metrics() for name, r in runs.items()}).T
    table.index.name = "strategy"
    table[COLUMNS].astype(float).to_csv(out / "backtests.csv", float_format="%.4f")
    print(table[COLUMNS].astype(float).round(3).to_string())

    rows = []
    for capital in (1e6, 1e8, 1e9, 1e10, 1e11):
        result = run(momentum, capital=capital)
        m = result.metrics()
        daily = result.daily
        exposure = ((daily["long"] - daily["short"]) / daily["equity"]).mean()
        orders = result.orders
        rows.append({"capital": capital, "cagr": m["cagr"], "sharpe": m["sharpe"],
                     "costs_per_year": m["costs_per_year"],
                     "impact_per_year": daily["impact"].sum() / daily["equity"].mean() / m["years"],
                     "average_exposure": exposure,
                     "orders_capped": float((orders["status"] == "partial").mean())})
    capacity = pd.DataFrame(rows).set_index("capital")
    capacity.to_csv(out / "backtest_capacity.csv", float_format="%.4f")
    print(capacity.round(4).to_string())

    strategies = [RankStrategy(signal, top=6, bottom=bottom, every=every, low=low)
                  for signal in SWEEP_SIGNALS for every in (5, 21) for low in (False, True) for bottom in (0, 6)]
    grid = sweep(feed, strategies, signals=signals, start=START)
    grid.to_csv(out / "backtest_sweep.csv", float_format="%.4f")
    ranked = grid.sort_values("sharpe", ascending=False)
    print(ranked[["sharpe", "sharpe_before_costs", "cagr", "turnover", "probabilistic_sharpe",
                  "deflated_sharpe"]].head(10).round(3).to_string())

    curves = {name: runs[name].equity for name in list(runs)[:3]}
    curves["Weekly reversal (ret_5), 6 long / 6 short"] = runs["Weekly reversal (ret_5), 6 long / 6 short"].equity
    before = runs["Weekly reversal (ret_5), 6 long / 6 short"].returns_before_costs
    curves["Weekly reversal, before costs"] = pd.concat(
        [pd.Series([1.0], index=runs["SPY buy and hold"].equity.index[:1]), (1 + before).cumprod()])
    equity = pd.DataFrame({name: curve / curve.iloc[0] for name, curve in curves.items()})
    month_end = pd.concat([equity.iloc[:1], equity.groupby(equity.index.to_period("M")).tail(1)])
    month_end = month_end[~month_end.index.duplicated()]
    month_end.index.name = "date"
    month_end.to_csv(out / "backtest_equity.csv", float_format="%.5f")
    print(f"done in {time.perf_counter() - began:.0f}s; best deflated Sharpe {grid['deflated_sharpe'].max():.3f}")


if __name__ == "__main__":
    main()
