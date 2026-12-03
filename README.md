# quantlab: ML Trading Research Platform

A research platform for learning to predict short-term price moves, proving the strategy in a
backtest that cannot see the future, and then trading it live against my own
[low-latency exchange](https://github.com/ramp02/low-latency-exchange).

> **Status:** Stage 3 of 7 complete: the data layer, features and labels that provably cannot see
> the future, and an event-driven backtester that charges for everything. Next: models, with
> walk-forward and purged cross-validation.

Most trading-strategy projects fail before they start, in the data. Prices are silently adjusted
and re-adjusted, vendors correct history, splits and dividends are mixed up, and a backtest ends up
using numbers nobody could have known at the time. So Stage 1 is a data layer built to make those
mistakes impossible, not just unlikely. Stage 2 does the same for features and labels: each one is
causal by construction, and three independent checks prove it on 26 years of real data. Stage 3
simulates trading them: only at prices the strategy could have got, paying every cost a real
account pays, and with statistics that say what a Sharpe ratio is worth after many tries.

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

## Stage 3: a backtester that charges for everything

Most backtests flatter. They fill at the price that triggered the decision, trade any size for
free, and report the best of many attempts as if it were the only one. This one is event-driven,
charges what a real account pays, and deflates its own results.

**Event-driven, with the labels' timing**
- The market, the strategy, the broker and the portfolio communicate only through events in one
  time-ordered queue: the open at 09:30, fills, the close at 16:00, and new orders
- A strategy decides at a close and its orders fill at a later open, so it can never trade at a
  price it has already seen. `delay` adds sessions of latency
- A decision sets target positions, which stand until the next one. Orders are day orders capped
  at 5% of the stock's volume, and the engine re-orders the rest after each close, the way a desk
  works a large order. A halt cancels the day's order, and it is tried again
- Strategies see the market only through a `Context` that has no way to ask for tomorrow, and the
  same interface will trade live in Stage 6, with the exchange in place of the simulated broker
- A 26-year run over 25 symbols (6,500 sessions) takes 1 to 3 seconds; the 80-strategy sweep,
  about 2 minutes

**Every cost a real account pays**

| Cost | Model |
|---|---|
| Commission | Interactive Brokers fixed pricing: $0.005 a share, $1 minimum, 1% of the trade at most |
| Spread | half the bid-ask spread, 5 basis points, on every trade |
| Market impact | square-root law: σ √(Q / V) of the price, with σ and V from the 21 sessions *before* the trade |
| Volume | each fill at most 5% of average daily dollar volume |
| Borrowing | 50 basis points a year on short positions, which also pay the dividends |

**Books like a brokerage account:** positions are whole as-traded shares. A split multiplies
them before the open, pays any fraction of a share in cash (cash in lieu) and rescales orders still
waiting; a dividend pays cash. No adjusted prices anywhere, and every dollar of cash is accounted
for. Cash earns no interest, which slightly understates any strategy that holds some.

**Statistics that know they are estimates:** Sharpe ratio before and after costs, Sortino, maximum
drawdown and the longest time to recover, CAGR, turnover, costs a year, and alpha and beta to SPY.
The **probabilistic Sharpe ratio** is the probability that the true Sharpe ratio is above zero,
given the record's length, skew and fat tails. The **deflated Sharpe ratio** asks the same against
the Sharpe ratio the best of N worthless strategies would reach by luck; every sweep reports it.

**Proof**

| Check | Result |
|---|---|
| Independent recursion | Equity from prices and weights alone, with no engine code, matches the engine to 1e-10 over 300 sessions of random leveraged long-short books |
| Foresight on random walks | Knowing the next open-to-open return (exactly what a position earns): Sharpe 50. The same signal one day late: −0.7. Tonight's gap, which comes before the fill: **0.03** |
| A planted look-ahead bug | Filling at the decision's close instead of the next open: the gap signal jumps to **23.8** and the tests fail |
| Mutation check | 7 planted bugs (filling at the decision price, impact from same-day volume, orders or targets not following a split, shorts not paying dividends, the wrong slippage sign on sales, borrow charged on longs): **all caught** by the tests ([`scripts/mutation_check.py`](scripts/mutation_check.py)) |
| Cash audit | Ten years with splits, dividends, shorts, costs and capped fills: final cash equals capital − fills − commission + dividends − borrow + cash in lieu, to 1e-9 |
| Statistics | PSR is calibrated on skewed returns (above 0.95 in 5.3% of samples whose true Sharpe ratio is the threshold; assuming normality, 9.6%). The expected best Sharpe ratio of 10, 100 and 1,000 trials is within 2.4%, 1.0% and 0.4% of simulation |

**Results on 26 years of real data** (24 large caps and SPY, from January 2001, $1 million)

![Growth of $1 after every cost](docs/backtests.png)

| Strategy | CAGR | Sharpe | before costs | Max drawdown | Turnover a year | Costs a year |
|---|---:|---:|---:|---:|---:|---:|
| SPY, buy and hold | 8.9% | 0.54 | 0.54 | −55% | 0.01× | 0.00% |
| Equal weight, 24 stocks, monthly | 15.2% | 0.81 | 0.82 | −48% | 0.3× | 0.05% |
| 12-1 momentum, top 6, monthly | 18.8% | 0.88 | 0.91 | −57% | 3.0× | 0.89% |
| ... orders 1 day late | 18.6% | 0.87 | 0.90 | −57% | 3.0× | 0.87% |
| ... orders 5 days late | 17.8% | 0.83 | 0.86 | −60% | 3.0× | 0.82% |
| Weekly reversal, 6 long and 6 short | −5.6% | −0.45 | 0.09 | −81% | 37× | 6.53% |
| ... orders 1 day late | −5.1% | −0.42 | 0.12 | −76% | 37× | 6.38% |

- **Costs decide fast strategies.** Stage 2 measured short-term reversal: last week's return
  predicts next week's with the opposite sign (IC −0.012, t = −2.2). Trading it every week turns
  the book over 37 times a year: before costs it roughly breaks even, and after them it loses 5.6%
  a year. A measurable effect is not necessarily a tradable one
- **Slow signals barely care about latency:** momentum loses 0.2% a year when its orders are a day
  late, and 1.1% at five days
- **Survivorship sets the bar.** Equal weight beats SPY by 6% a year, mostly because the 24
  stocks are today's survivors. So momentum should be judged against equal weight on the same
  universe, not against SPY: 3.6% a year better, in one 24-stock sample

**Capacity:** the same momentum strategy with more money. Impact grows with the square root of
size until the volume cap binds; beyond that, more and more of the money cannot be invested at all.

| Capital | CAGR | Sharpe | Impact a year | Average invested | Orders hitting the volume cap |
|---|---:|---:|---:|---:|---:|
| $1 million | 18.8% | 0.88 | 0.56% | 100% | 0% |
| $100 million | 17.1% | 0.81 | 2.12% | 100% | 57% |
| $1 billion | 16.1% | 0.77 | 1.90% | 99% | 91% |
| $10 billion | 12.9% | 0.71 | 0.99% | 82% | 99% |
| $100 billion | 8.8% | 0.76 | 0.39% | 48% | 100% |

**A sweep, deflated:** 80 rank strategies, from 10 features in both directions, rebalanced weekly
or monthly, long only or long-short.

![80 strategies against the best Sharpe ratio luck alone would give](docs/sweep.png)

- The best, long-only momentum, has a Sharpe ratio of 0.88 and a probabilistic Sharpe ratio of
  1.00: on its own, it looks certain. But the 80 Sharpe ratios spread so widely that the best of
  80 strategies with no skill at all would be expected to reach 1.16, and its **deflated Sharpe
  ratio is 0.08**
- That test is conservative here, because long-only books share the market's return and widen the
  spread. The long-short half tells the same story without that: its best (0.57, long the stocks
  with the most idiosyncratic volatility) is below the 0.73 that luck gives among 40, and it is
  Stage 2's survivorship bias again
- Costs take 0.16 of Sharpe ratio on average from weekly strategies and 0.07 from monthly ones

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

quantlab backtest hold SPY                                  # buy and hold, with every cost
quantlab backtest equal --every 21                          # equal weights, rebalanced monthly
quantlab backtest rank mom_12_1 --top 6 --save runs/mom     # long the top 6 by a feature, saved
quantlab backtest rank ret_5 --top 6 --bottom 6 --low --every 5 --delay 1 --capital 1e8
quantlab backtest sweep --csv sweep.csv                     # 80 variants, each with its deflated Sharpe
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

from quantlab.backtest import Backtest, CostModel, RankStrategy, Strategy, sweep

class LowVolatility(Strategy):                     # sees only a Context: nothing after today
    def decide(self, ctx):
        if ctx.step % 21:
            return None                            # let the last decision stand
        calm = ctx.signal("vol_63").nsmallest(6)
        return {symbol: 1 / 6 for symbol in calm.index}

signals = features.compute(panel, benchmark="SPY")
result = Backtest(panel, LowVolatility(), signals=signals, capital=1e7, delay=1,
                  costs=CostModel(half_spread_bps=10)).run()
result.metrics()                  # Sharpe before and after costs, drawdown, turnover, PSR, alpha, beta
result.trades, result.orders      # every fill with its costs, every order and how it ended
sweep(panel, [RankStrategy("mom_12_1", top=n) for n in (3, 6, 9)], signals=signals)   # deflated Sharpe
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
 dataset (Parquet + fingerprint) --> IC with Newey-West errors --> models (Stage 4)
        |
        v
 event queue (time, priority, arrival)                 one strategy interface, simulated or live (Stage 6)
   09:30 SessionOpen --> splits, dividends, cash in lieu --> SimulatedBroker: due orders fill at the open
   09:30 Fill        --> Portfolio: shares, cash, commission, spread, impact
   16:00 SessionClose --> borrow fee, mark to the close --> Strategy.decide(Context) --> target shares
   16:00 OrderSubmitted --> broker, for the open 1 + delay sessions later (volume cap, square-root impact)
        |
        v
 Result: daily books, fills, orders --> Sharpe, drawdown, turnover, PSR, deflated Sharpe over a sweep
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
| **Event-driven backtester, not vectorised** | Slower than array arithmetic, but orders, partial fills, halts, splits during a pending order and latency all fall out naturally, and the same strategy code can later trade live. An independent vectorised recursion in the tests checks it. |
| **Market-on-open fills only** | A decision uses the close, so the earliest honest fill is the next open. A strategy cannot express an order at a price it has already seen. |
| **Volume and volatility from before the open** | Impact and the volume cap use the 21 sessions before the trade: nobody knows a day's volume at its open. |
| **Targets in shares, worked over several sessions** | A large rebalance is a day order capped at 5% of volume, and the engine re-orders the rest after each close, as a desk works an order. Shares, not weights, so a book drifts with prices between decisions. |
| **Books in as-traded shares** | Like a brokerage account: splits multiply shares, dividends pay cash, split fractions are paid in lieu, and pending orders are rescaled. No adjusted prices, so nothing in the books depends on the future. |
| **Deflated Sharpe on every sweep** | The best of many backtests is biased upwards even if none works. The sweep reports the probability each one beats the best that luck alone would produce. |

## Testing

**130 tests** (plus a live Yahoo test, run with `pytest -m network`), run on every push by GitHub Actions:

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
- **Backtester:** the engine against an independent returns recursion (to 1e-10); buy and hold
  through a split and a dividend by hand; cash in lieu; shorts paying borrow and dividends;
  commission, spread and square-root impact by hand, on both sides; a fill unchanged when that
  day's volume changes; the volume cap splitting an order over three sessions; halts; a split while
  an order waits; latency; risk limits; the cash of a ten-year run explained to the cent; signals
  that know the future to different degrees (only what comes after the fill may pay); PSR
  calibration and the expected maximum Sharpe against simulation; determinism and save/load; the CLI

## Roadmap

| Stage | | |
|---|---|---|
| 1 | Data layer: point-in-time Parquet store, DuckDB SQL, adjustment, quality checks | ✅ |
| 2 | Feature pipeline and labelling, with tests that no feature sees the future | ✅ |
| 3 | Event-driven backtester: fees, slippage, latency; Sharpe, drawdown, deflated Sharpe | ✅ |
| 4 | Models (baseline, LightGBM, PyTorch) with walk-forward and purged cross-validation, MLflow | |
| 5 | Exchange recorder and order-book features (microprice, imbalance) | |
| 6 | Live trading client against the exchange, risk controls, dashboard | |
| 7 | Results write-up and demo | |
