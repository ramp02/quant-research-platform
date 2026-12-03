# quantlab: ML Trading Research Platform

A research platform for learning to predict short-term price moves, proving the strategy in a
backtest that cannot see the future, and then trading it live against my own
[low-latency exchange](https://github.com/ramp02/low-latency-exchange).

> **Status:** Stage 1 of 7 complete: the data layer. Next: the feature pipeline and labelling, with
> tests that prove no feature can see the future.

Most trading-strategy projects fail before they start, in the data. Prices are silently adjusted
and re-adjusted, vendors correct history, splits and dividends are mixed up, and a backtest ends up
using numbers nobody could have known at the time. So Stage 1 is a data layer built to make those
mistakes impossible, not just unlikely.

## What works today

**Point-in-time store (Parquet, append-only)**
- Every row carries the time it was ingested, and **nothing is ever overwritten**: a re-download
  appends only new rows, *revised* rows and tombstones for rows the vendor dropped
- `bars_asof('2026-06-30')` rebuilds the data exactly as it was known at that moment, so a backtest
  can be re-run months later on identical numbers even after the vendor changes history
- Re-ingesting unchanged data writes nothing; incremental updates re-fetch a 14-day overlap on
  purpose, so vendor corrections are caught and recorded as revisions
- Atomic writes (temp file, then rename), Hive partitions by symbol, readable by any Parquet tool

**As-traded prices, adjustment computed at query time**
- Yahoo's "unadjusted" prices are in fact already split-adjusted, and change again every time a
  company splits: it reports AAPL's close on 28 Aug 2020 as $124.81, but AAPL really closed at
  **$499.23** (it split 4-for-1 on 31 Aug). The loader rebuilds the **as-traded** prices, volumes and
  dividends, which a future split can never change, and stores those
- Split and dividend adjustment (CRSP convention) is computed in SQL at query time, so adjusted
  prices are never stale. It matches Yahoo's own adjusted close to **about one part in a million**
  on 24 of 25 real symbols, checked automatically on every download (the 25th led to a vendor error, below)
- A separate `returns` view gives each holder's *exact* total return, `s * (C_t + D) / C_(t-1)`,
  because the adjusted-price convention is only correct to first order across ex-dividend dates
  (a property-based test caught this distinction)

**Data quality**
- Nine checks written as SQL: OHLC consistency, non-positive prices, negative volume, unexplained
  jumps, dividends larger than the price, duplicate dividends, actions on closed days, missing
  sessions (relative to the rest of the universe), stale prices
- **Reviewed corrections**: vendor errors are fixed in [`corrections.csv`](src/quantlab/data/corrections.csv),
  kept in git and applied by the SQL views on top of the stored data, which itself stays untouched

**SQL over everything (DuckDB)**
- No database server and no loading step: DuckDB queries the Parquet files in place
- Views: `bars`, `actions`, `adjusted`, `returns`, the `_asof(ts)` versions of each, and `bars_history`
  with every version of every row
- Adjustment in SQL: `ASOF JOIN` to find the close before each ex-date, a window function for the
  running product of factors, a second `ASOF JOIN` to give each bar its factor

## Found in real data

Running the quality report on 24 large US stocks and SPY since 2000 (165,000 bars and 4,100
corporate actions):

| Finding | What it was |
|---|---|
| KO: 0.72% gap between our adjusted close and Yahoo's | Yahoo lists Coca-Cola's Q3 2001 dividend **twice**: a phantom double-size entry on 12 Sep 2001, when US markets were closed after 9/11, and the real one on 17 Sep. Yahoo's own adjusted close ignores the phantom; anyone using its dividend data directly does not. Fixed with a reviewed correction. |
| Every symbol "revised" between two downloads 3 minutes apart | Downloading during market hours stores today's still-changing partial bar (DIS even had an open below its low). The default end date is now the last *completed* session. |
| HD: two $0.05 dividends one day apart (Nov 2001) | Probably the same dividend listed twice, and Yahoo's adjusted close includes both. Flagged but not corrected: a correction needs a second source. |
| AAPL −52% on 29 Sep 2000, NVDA +42% on 7 Mar 2000 | Real events (a profit warning; the Xbox chip deal). The check reports them so a human decides. |

## Usage

```bash
pip install -e ".[dev]"

quantlab fetch                          # 24 large caps + SPY since 2000, from Yahoo Finance
quantlab fetch AAPL MSFT --start 2015-01-01
quantlab update                         # bring every stored symbol up to the last completed session
quantlab info                           # symbols, date ranges, splits, dividends, versions
quantlab quality --details              # data-quality report
quantlab sql "SELECT symbol, avg(log_return) * 252 AS annual_log_return FROM returns GROUP BY 1"

quantlab --data demo fetch AAA BBB CCC --source synthetic   # generated data, no network
```

From Python:

```python
from quantlab.data.catalog import Catalog

with Catalog("data") as cat:
    prices = cat.prices(["AAPL", "MSFT", "SPY"], start="2015-01-01")         # date x symbol, adjusted
    as_known_then = cat.prices(["AAPL"], as_of="2026-06-30")                   # point in time
    corr = cat.sql("SELECT corr(a.log_return, b.log_return) FROM returns a "
                   "JOIN returns b USING (date) WHERE a.symbol = 'AAPL' AND b.symbol = 'SPY'")
```

## Architecture

```
 Yahoo Finance (free)      synthetic source (tests, demos)      exchange recorder (Stage 5)
        |                            |                                   |
        v                            v                                   v
 normalize: undo split-adjustment, check our adjusted close against the vendor's
        |
        v
 Loader: incremental windows + 14-day overlap, last completed session only
        |
        v
 ParquetStore (append-only)    bars/symbol=X/v<ingest time>.parquet
        |                      actions/symbol=X/v<ingest time>.parquet
        |                      ingests/  what every download changed, and its checks
        v
 DuckDB Catalog   bars_history -> bars_asof(ts) -> adjusted_asof(ts) -> returns
        |         + corrections.csv (reviewed, in git)
        v
 quality report (SQL)        research, features (Stage 2), backtests (Stage 3)
```

| Decision | Why |
|---|---|
| **Store as-traded, adjust at query time** | Adjusted prices change every time a company splits or pays a dividend; stored adjusted prices go stale. As-traded prices never change. |
| **Append-only with ingest timestamps** | Vendors revise history. Without versions, a backtest cannot be reproduced and can quietly use data that did not exist at the time. |
| **Tombstones only inside the requested window** | A download of January says nothing about February, so only rows inside the window it covered can be marked deleted. |
| **Corrections as a reviewed CSV, not edits** | The stored vendor data stays exactly what the vendor said; fixes are visible, explained and code-reviewed. |
| **Parquet + DuckDB** | Columnar files any tool can read, and full analytical SQL (window functions, `ASOF JOIN`) with no server to run. |
| **Last completed session as the default end** | A bar downloaded while the market is open is incomplete and would be "revised" on every later download. |
| **Synthetic source with real corporate actions** | Every test runs offline and deterministically, including splits and dividends, so CI never depends on Yahoo. |

## Testing

**52 tests** (plus a live Yahoo test, run with `pytest -m network`), run on every push by GitHub Actions:

- **Adjustment:** hand-worked splits, dividends, same-day split and dividend, non-trading ex-dates,
  and a **property-based test** (Hypothesis, 200 random price paths with random splits and
  dividends) that the adjusted series follows the convention exactly
- **SQL vs reference:** the DuckDB adjustment matches the pandas reference implementation to 1e-12
  on 25 years of synthetic data; the `returns` view matches a holder's exact total return
- **Yahoo conversion:** a round trip through Yahoo's split-adjusted format recovers the as-traded
  data exactly; the AAPL 2020 split; detection of a dividend the vendor did not apply
- **Store:** idempotent re-ingest, revisions, point-in-time queries before and after a revision,
  tombstones inside and outside the window, deleted rows that come back, strictly ordered versions
  across processes, floating-point noise not counted as a revision
- **Quality:** clean data passes; a planted example of each of the nine problems is found; a
  correction clears the problem it fixes
- **Loader and CLI:** stepwise incremental updates equal one full download; the overlap catches a
  vendor revision; the end-to-end CLI on synthetic data

## Roadmap

| Stage | | |
|---|---|---|
| 1 | Data layer: point-in-time Parquet store, DuckDB SQL, adjustment, quality checks | ✅ |
| 2 | Feature pipeline and labelling, with tests that no feature sees the future | |
| 3 | Event-driven backtester: fees, slippage, latency; Sharpe, drawdown, deflated Sharpe | |
| 4 | Models (baseline, LightGBM, PyTorch) with walk-forward and purged cross-validation, MLflow | |
| 5 | Exchange recorder and order-book features (microprice, imbalance) | |
| 6 | Live trading client against the exchange, risk controls, dashboard | |
| 7 | Results write-up and demo | |
