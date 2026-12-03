# quantlab: ML Trading Research Platform

A research platform for learning to predict short-term price moves, proving the strategy in a
backtest that cannot see the future, and then trading it live against my own
[low-latency exchange](https://github.com/ramp02/low-latency-exchange).

> **Status:** Stage 2 of 7 complete: the data layer, and features and labels that provably cannot
> see the future. Next: the event-driven backtester.

Most trading-strategy projects fail before they start, in the data. Prices are silently adjusted
and re-adjusted, vendors correct history, splits and dividends are mixed up, and a backtest ends up
using numbers nobody could have known at the time. So Stage 1 is a data layer built to make those
mistakes impossible, not just unlikely. Stage 2 does the same for features and labels: each one is
causal by construction, and three independent checks prove it on 26 years of real data.

## Stage 1: the data layer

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

## Stage 2: features and labels that cannot see the future

Look-ahead bias is the classic way a backtest lies: a feature that quietly uses information from
after the decision makes any strategy look brilliant, and nothing about the numbers looks wrong.

**Causal by construction**
- Features never touch adjusted prices. A backward-adjusted price is computed from the future: a
  2005 price is scaled by every split and dividend that came after it, so a stock that went on to
  split many times (one that did well) has a tiny adjusted price in 2005. Every feature is built
  instead from **per-bar quantities** that use only that bar and the one before: total returns
  through splits and dividends, overnight and intraday returns, the high-low range, dollar volume,
  and the benchmark's return over the same interval
- Every feature is a fixed window with an **exact declared lookback**. No exponential moving
  averages: their infinite memory means a live system with a finite buffer could only approximate them
- **39 features**: 32 per stock (momentum, trend, mean reversion, volatility, tail risk, liquidity,
  overnight versus intraday, market-relative, calendar) and 7 cross-sectional ranks

**Labels that start after the decision**
- Features use everything up to the close of day t. A decision made then can only be executed at
  the next open, so **every label starts there**. Entering at the close used to make the decision
  is a classic one-bar slip, ruled out by construction
- Four kinds: forward return, excess over SPY, demeaned across the universe (market-neutral), and
  **triple barrier** (Lopez de Prado): a profit-take and a stop-loss at multiples of the trailing
  volatility, or a time limit
- Every label records **`t1`**, the date its outcome is known. The dataset builder refuses any row
  whose label is known by its own decision date, and Stage 4's purged cross-validation uses `t1`
- Overlapping labels share information, so each row is weighted by its label's **average uniqueness**
- A saved dataset records a **fingerprint** of the feature code, the label spec, and the moment of
  the data it was built from: the store is append-only, so `--as-of` that moment rebuilds it exactly

**Proof: three independent checks and a statistical test**

| Check | How | On 24 stocks and SPY, 2000 to 2026 |
|---|---|---|
| Truncation audit | Cut the history at a date, recompute, compare with the full-history values up to the cut, bit for bit | 25.2 million values at 8 cut dates: **0 changed** |
| Lookback audit | Recompute each feature from exactly its declared lookback (must match) and from one bar fewer (must be NaN) | 7,680 recomputations: **all exact** |
| Live engine | Keep only the 253 bars each symbol needs and update session by session | **Bit-identical** to batch, about 0.3 s per session |
| Random walks | On driftless random walks nothing can predict returns, so any feature with an IC is peeking | Largest \|t\| across 36 features: 2.3. A label entered one bar early: **t = 49** |

The tests plant five canary features with classic leaks (a centred window, tomorrow's return, a
full-sample z-score, the adjusted price level, trading days left in the month), and both audits
must flag exactly those five. A 2-for-1 split inserted into the history leaves every feature and
every label unchanged **bit for bit** (halving and doubling are exact in binary floating point, so
the test can demand exact equality).

**What the features say about real stocks**

![Information coefficient of each feature, 5-day and 21-day labels](docs/feature_ic.png)

- **Short-term reversal:** yesterday's return predicts the next week's with the opposite sign (IC
  −0.013, Newey-West t = −3.8), as the academic literature finds
- **Momentum:** the 12-month return skipping the last month predicts the next week (IC +0.024, t = 3.4)
- **The volatility rows are a bias, not an edge.** In broad samples, volatile stocks have tended to
  do *worse*. Here they did better, most likely because of survivorship: the universe is 24
  companies that are large *today*, so the volatile names of 2001 in it are the ones that survived
  and grew (NVDA, AMZN, AAPL). Free data has no delisted stocks, so the bias is stated, not hidden
- With 36 features tested, |t| = 2.3 is what pure noise produced in the random-walk test, so only
  |t| above 3 deserves a second look. Stage 3's deflated Sharpe ratio corrects for multiple testing formally
- Rank IC ignores anything common to all stocks on a date, so forward, excess and demeaned labels
  give the same table; they differ for models trained on pooled returns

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

quantlab features list                                      # 39 features, groups and lookbacks
quantlab features ic --label demeaned --horizon 5           # information coefficient of each feature
quantlab features build --label triple_barrier --horizon 10 # save a training dataset as Parquet
quantlab features audit                                     # truncation and lookback audits on your data
```

From Python:

```python
from quantlab.data.catalog import Catalog
from quantlab.dataset import build
from quantlab.features import OnlineFeatureEngine, default_features, load_panel
from quantlab.labels import LabelSpec

with Catalog("data") as cat:
    prices = cat.prices(["AAPL", "MSFT", "SPY"], start="2015-01-01")         # date x symbol, adjusted
    as_known_then = cat.prices(["AAPL"], as_of="2026-06-30")                   # point in time
    panel = load_panel(cat)                    # as-traded bars with each bar's split ratio and dividend

features = default_features()
data = build(panel, features, LabelSpec("triple_barrier", horizon=10), benchmark="SPY")
data.X, data.y, data.weight, data.t1           # t1: when each label is known, for purged CV
data.save("data/datasets/tb10.parquet")        # with the feature fingerprint and label spec

live = OnlineFeatureEngine(features).seed(panel)   # keeps the last 253 bars per symbol
todays_features = live.update(todays_bars)         # identical to what research computed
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
        |         + corrections.csv (reviewed, in git)    panel_asof(ts): each bar's split and dividend
        v
 per-bar inputs: total returns through splits and dividends, overnight/intraday, range, dollar volume
        |
        +--> 32 fixed-window features + 7 ranks ---- batch, or live from 253-bar buffers (identical)
        |
        +--> labels from the next open: forward, excess, demeaned, triple barrier; t1; uniqueness
        v
 dataset (Parquet + fingerprint) --> IC with Newey-West errors --> backtests (Stage 3), models (Stage 4)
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
| **Features from per-bar returns, never adjusted price levels** | An adjusted price level is computed from later splits and dividends. A per-bar return uses only its bar and the one before. |
| **Fixed windows with exact declared lookbacks** | A live engine can keep a short buffer and still reproduce the research values bit for bit: one implementation, not two that drift apart. |
| **Labels enter at the next open** | The close a decision is based on cannot also be its fill price. |
| **Triple-barrier labels need the whole horizon** | Near the end of the data some barriers have been hit and some not yet. Keeping only the hit ones would bias the last weeks towards big moves, so all are dropped. |
| **Rank IC with Newey-West errors** | Labels over h days overlap, so daily ICs are correlated, and a naive t-statistic overstates significance by roughly √h. |
| **Fingerprint the feature code** | A dataset records a hash of the code that built it, so one built by older code cannot pass for current. |

## Testing

**96 tests** (plus a live Yahoo test, run with `pytest -m network`), run on every push by GitHub Actions:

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
- **Features:** truncation and lookback audits on ten years of synthetic data with splits and
  dividends; five canary leaks caught by both audits; the live engine matches batch session by
  session, through a trading halt and with the benchmark in the universe; split invariance bit for
  bit; values against textbook formulas (pandas rolling windows, a regression beta, hand-worked RSI
  and Parkinson volatility); corporate actions on non-trading days land on the next bar
- **Labels:** a hand-worked forward return through a split and a dividend; triple barrier against a
  plain-loop reference implementation; scrambling every bar after `t1` changes no label; excess and
  demeaned identities; uniqueness by hand
- **Datasets and IC:** rows join features at t to labels after t; a label known at its own decision
  date is refused; Parquet round trip with provenance; Spearman IC against a direct computation;
  Newey-West by hand; the random-walk leak test and a check that it catches a real leak

## Roadmap

| Stage | | |
|---|---|---|
| 1 | Data layer: point-in-time Parquet store, DuckDB SQL, adjustment, quality checks | ✅ |
| 2 | Feature pipeline and labelling, with tests that no feature sees the future | ✅ |
| 3 | Event-driven backtester: fees, slippage, latency; Sharpe, drawdown, deflated Sharpe | |
| 4 | Models (baseline, LightGBM, PyTorch) with walk-forward and purged cross-validation, MLflow | |
| 5 | Exchange recorder and order-book features (microprice, imbalance) | |
| 6 | Live trading client against the exchange, risk controls, dashboard | |
| 7 | Results write-up and demo | |
