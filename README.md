# quantlab: ML Trading Research Platform

A research platform for learning to predict short-term price moves, proving the strategy in a
backtest that cannot see the future, and then trading it live against my own
[low-latency exchange](https://github.com/ramp02/low-latency-exchange).

> **Status:** Stage 5 of 7 complete: the data layer, features and labels that provably cannot see
> the future, an event-driven backtester that charges for everything, models (ridge, LightGBM,
> PyTorch networks) validated walk-forward and tracked in MLflow, and order-book features from an
> hour recorded off my own exchange. Next: a live trading client against the exchange.

Most trading-strategy projects fail before they start, in the data. Prices are silently adjusted
and re-adjusted, vendors correct history, splits and dividends are mixed up, and a backtest ends up
using numbers nobody could have known at the time. So Stage 1 is a data layer built to make those
mistakes impossible, not just unlikely. Stage 2 does the same for features and labels: each one is
causal by construction, and three independent checks prove it on 26 years of real data. Stage 3
simulates trading them: only at prices the strategy could have got, paying every cost a real
account pays, and with statistics that say what a Sharpe ratio is worth after many tries. Stage 4
trains models on them, and spends most of its effort on the validation: on random walks,
cross-validation on shuffled rows finds a strong signal where there is none, so every result is
walk-forward, and tests prove that no prediction uses the future. Stage 5 records my own
exchange's order books and asks what they predict over the next few seconds, measured so that
not even the evaluation can see the future.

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

## Stage 4: models that are only ever scored on the future

With labels 21 days long, the easiest way to fool yourself is the validation, not the model.
Monday's label and Tuesday's share 20 of their 21 days, so cross-validation on shuffled rows tests
a model on near-copies of rows it trained on, and on random walks, where nothing can be predicted,
it reports a strong signal. So this stage builds validation that cannot leak, proves it on data
with nothing to find, and only then lets models compete, against a baseline that learns nothing.

**Validation that respects time**
- Folds are blocks of dates, never rows: the 24 stocks on one date share its news
- Each label knows its window: decided at `t0`, known at `t1` (early, if a barrier is hit) and
  over at `end`, when its full horizon has passed
- **Purged k-fold:** training labels whose window overlaps the test block are removed, and an
  **embargo** also removes those starting in the 21 sessions after it (López de Prado)
- **Walk-forward**, for every headline number: every 252 sessions, retrain on all the labels whose
  horizon had ended by then, and predict the next 252. The first prediction comes after five years
  of history, and every row with complete inputs gets one, including the last weeks whose labels
  are not known yet, as it would live
- Within each training window, the target ranks, the sample weights (average uniqueness) and the
  early-stopping holdout come from that window's labels alone

**Models**

| Model | |
|---|---|
| Momentum, no learning | 12-1 month momentum as the prediction: the baseline a model has to beat |
| Ridge | weighted least squares with an L2 penalty, in closed form |
| LightGBM | shallow, heavily regularised trees (15 leaves, at least 500 rows a leaf, subsampled); early stopping picks how many |
| MLP (PyTorch) | two hidden layers (64 and 32), dropout and weight decay |
| LSTM (PyTorch) | reads each stock's last 20 days of inputs; its last hidden state gives the score |
| Ensemble | the average rank of the four learned models' predictions |

All of them see the same 29 features, ranked across the stocks each day and scaled to [−1, 1] (as
in Gu, Kelly and Xiu 2020), and learn the rank of each stock's 21-day market-neutral return. Early
stopping watches the most recent 20% of a training window, purged, and the whole window is then
refit. Every run reproduces bit for bit, and goes into **MLflow** with its parameters, the data's
fingerprint, its metrics, predictions and daily returns. `quantlab model runs` lists them, and
each new run's deflated Sharpe ratio counts every run so far.

**Proof**

| Check | Result |
|---|---|
| A leak on random walks | Nothing in a random walk can be predicted. A LightGBM free to memorise, on 10 random-walk panels: shuffled k-fold finds an IC of **+0.62** on average (every panel between 0.57 and 0.64, t 26 to 42). K-fold by date: +0.045. Purged k-fold: +0.008. Walk-forward: +0.011 (single panels from −0.14 to +0.16: ten stocks can trend or reverse by chance for years) |
| Truncation audit | Delete all the data after a date: every prediction before it stays the same bit for bit, for ridge, LightGBM, the MLP and the LSTM, with triple-barrier labels and a trading halt across a retrain. It caught a real bug in the first version, which trained on labels already *known* (a barrier hit early) rather than labels whose horizon had *ended*: near a retrain, that selects the big moves |
| Planted signals | A target of 0.4·x0 + 0.8·x1·x2 plus noise: ridge finds the linear part only, LightGBM and the MLP find the interaction too. A signal lagged 4 days: an LSTM with a 5-day window finds it (IC above 0.6); with a 3-day window, or the MLP, nothing |
| Mutation check | 8 planted pipeline bugs (no purge, no embargo, training on unfinished labels, folds trained up to the end of their block, the target ranked with future labels, weights from the whole dataset, early stopping on overlapping rows, LSTM windows one day ahead): **all caught**. With Stage 3's, 15 of 15 |

**Results on 26 years of real data:** 24 large caps, 21-day market-neutral returns, predictions
walk-forward from January 2006, and backtests from the same day: monthly, $1 million, every cost.

First, one model validated four ways, with its brakes on (as used) and off (free to memorise:
300 trees of 31 leaves, 20 rows a leaf, no early stopping). The backtests hold the 6 top-ranked
stocks and short the 6 bottom-ranked.

![The same model under four validation schemes](docs/validation.png)

| Validation | IC | t | Sharpe | Free to memorise: IC | t | Sharpe |
|---|---:|---:|---:|---:|---:|---:|
| Shuffled k-fold | +0.139 | 13.1 | 1.40 | +0.374 | 45.3 | **3.89** |
| K-fold by date | +0.031 | 2.8 | 0.61 | +0.034 | 3.3 | 0.22 |
| Purged k-fold, 21-day embargo | +0.028 | 2.6 | 0.21 | +0.028 | 2.8 | 0.31 |
| Walk-forward | +0.028 | 2.5 | 0.37 | +0.009 | 0.8 | **−0.16** |

- **Shuffled k-fold turns an overfit model into a Sharpe ratio of 3.9**, and 40% a year. Validated
  walk-forward, the same model loses money
- The more freedom a model has, the bigger the lie: shuffling adds 1.0 to the Sharpe ratio of the
  model as used, and 4.0 to the one free to memorise
- Even purged k-fold flatters the memoriser (IC 0.028, against 0.009 walk-forward): it scores each
  year with a model that has also seen the years after it. Only walk-forward is used from here on

Then every model, walk-forward over the same 20 years, against momentum and the baselines:

![Every model against momentum and the baselines](docs/models.png)

| Model | IC | t | Years IC > 0 | Long only: CAGR | Sharpe | Long-short: CAGR | Sharpe | Deflated Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Momentum, no learning | +0.014 | 0.9 | 12 of 21 | 17.3% | 0.81 | −0.6% | 0.00 | 0.01 |
| Ridge | +0.035 | 2.7 | 13 of 21 | 20.8% | 0.85 | 3.1% | 0.37 | 0.30 |
| LightGBM | +0.026 | 2.3 | 11 of 21 | 20.8% | 0.87 | 3.6% | 0.46 | 0.45 |
| MLP | +0.029 | 2.5 | 15 of 21 | 20.8% | 0.84 | 4.5% | 0.51 | 0.54 |
| LSTM | +0.021 | 1.9 | 10 of 21 | 18.9% | 0.84 | 1.5% | 0.21 | 0.10 |
| Ensemble (average rank) | +0.033 | 2.7 | 13 of 21 | 20.6% | 0.84 | 4.2% | 0.49 | 0.50 |
| SPY, buy and hold | | | | 10.7% | 0.63 | | | |
| Equal weight, monthly | | | | 15.8% | 0.85 | | | |

Long only holds the 6 top-ranked stocks; long-short also shorts the 6 bottom-ranked. The deflated
Sharpe ratio is the long-short book's, among all 12 books tried.

- **Every learned model beats the baseline on IC:** 0.021 to 0.035, against momentum's 0.014,
  which is not significant on its own here. The simplest, ridge, ranks best: trees and networks
  find no interaction worth having, and early stopping kept them small (LightGBM between 1 and 139
  trees a year, the MLP mostly 1 to 4 epochs)
- **Long only, no model beats equal weight on risk.** The models earn 19% to 21% a year against
  15.8%, but with a beta of 1.1 to 1.2 and drawdowns of 64% to 68% (equal weight: 48%), and their
  Sharpe ratios (0.84 to 0.87) match equal weight's 0.85
- **Long-short, the edge is small and not significant.** Long the top 6 and short the bottom
  6, the Sharpe ratio after costs is 0.21 to 0.51. The best, the MLP's, has a deflated Sharpe ratio
  of 0.54 among the 12 books: no better than the best of 12 tries with no skill
- **It fades:** the ensemble's IC averaged 0.044 from 2006 to 2015, and 0.021 since
- **What the models learned is mostly survivorship.** Their predictions follow idiosyncratic
  volatility (rank correlation 0.41 to 0.75), illiquidity (Amihud's measure, 0.30 to 0.43) and a
  low correlation with the market. Among 24 of today's large caps, the more volatile, less traded
  names of 2006 are the ones that grew the most since: the bias Stages 2 and 3 found, learned by
  every model without being told. No model can tell a real effect from a biased universe; data
  with delisted stocks could
- t-statistics use Newey-West errors with 20 lags. On random walks they come out about 1.2 times
  too large (|t| above 2 in 9% of samples instead of 5%), so read t = 2.7 as about 2.3

The study is one script, [`scripts/model_study.py`](scripts/model_study.py), which can also log
all 14 books to MLflow. `quantlab model train` does the same for one model, and
`quantlab model runs` lists every run with the Sharpe ratio luck alone would give.

## Stage 5: order books recorded from my exchange

My [exchange](https://github.com/ramp02/low-latency-exchange) publishes its order books over a
WebSocket: every 50 ms, the top 10 levels of each book that changed and the trades since the last
frame (up to 50 a symbol, it turned out). This stage records that feed, checks it, turns it into
features that a live trader computes with the same code, and asks what they predict over the next
1 to 30 seconds, with Stage 4's walk-forward discipline. The data is an hour recorded while the
exchange's 12 trading bots (market makers, momentum and mean-reversion traders, fundamental
traders with a hidden fair value, and noise traders) traded three symbols.

**Recording**
- Every frame exactly as it arrived, stamped with its arrival time in nanoseconds: a strategy can
  only act on data once it has arrived, so the feed's batching and the network are in the data
- Each second of frames is a gzip member of its own, with its own CRC-32, decompressed and
  compared with its input before it is written (below: why). Files rotate every 10 minutes, are
  written as `.part`, and are synced to disk and renamed when complete; a crash costs at most the
  last second
- A dropped connection is retried with backoff and every gap is logged. The exchange sends a full
  snapshot to each new connection, including its last 50 trades; trade ids are sequential, so
  resent trades are kept once
- Parsing is a cache: books and trades go to Parquet, and deleting them just means re-parsing the
  raw frames, which are never modified. A damaged second or an unreadable frame is skipped,
  counted, and starts a new *segment*, just like a reconnection
- Quality checks: crossed or locked books, levels out of order or empty, one-sided books, trade id
  gaps, stalls, clocks that disagree, receive times that go backwards, unreadable stretches; and
  the latency from a trade at the exchange to its arrival

**Features**, every 100 ms per symbol, from one engine that takes one event at a time: research
replays a recording through it, and Stage 6 will feed it live.

| Group | Features |
|---|---|
| The book now | spread (ticks and bps), imbalance at the best quotes and over 3 and 10 levels, microprice against the mid, depth over 5 levels and its bid/ask ratio, gap to the second level on each side |
| Order flow | order flow imbalance over 1 and 5 s (Cont, Kukanov and Stoikov 2014), trade imbalance over 1, 5 and 30 s, trade rate and volume, last trade and VWAP against the mid |
| The mid's path | returns over 1, 5 and 30 s, realised volatility, distance from its 30 s mean, time since the last trade and since the last move |

- Window sums are kept in integers (shares, ticks, half-ticks squared), so a running sum is exact
  however long the engine runs
- Nothing is produced for 30 s after the start of each segment, while the longest window fills
- Labels: the mid's change 1, 5 and 30 s later, in bps, never across the end of a segment

**Measuring without leaking.** The obvious time-series IC correlates feature and label within each
minute. That centres the feature on the minute's mean, which is built from the minute's later rows
too: on a pure random walk, the mid's distance from its 30 s mean scored t = −7.3. So features are
scaled with their symbol's earlier rows only, labels are not centred at all (a market without drift
has no expected change), and the IC is the uncentred correlation over every row, with Newey-West
errors over its minute-by-minute contributions. Models are walk-forward: retrained every 5 minutes
on the labels known by then, after 15 minutes of history, with inputs and target scaled by each
training window's own statistics.

**What went wrong the first time.** My first hour-long recording lost 17.5 of its 60 minutes. In
two of its six files, gzip stopped with an invalid block partway through, after decoding hundreds
of lines of garbage. Each file was one compressed stream, flushed every second, and every part of
such a stream refers back to the 32 KB before it, so nothing after the damage could be read. The
cause was not in the recorder: both files held the same 512 random-looking bytes, repeated over
whole 4 KB pages, and so did 155 other files on that disk, among them a git object written hours
earlier and an installed library's source files. The storage under the file system was silently
overwriting pages of finished files (a read that bypasses the cache returns the same bytes). A
recorder cannot fix a disk, but it can make damage cost little and never pass unnoticed:
- each second is its own gzip member (any gzip reader still reads the file as one stream), so
  damage costs that second, and the reader finds the next member and carries on; the price is
  11% more bytes, since each member starts with an empty dictionary
- each member is decompressed and compared with its input before it is written, which catches a
  compressor or memory fault; one that fails is compressed again at another level, and at last
  stored uncompressed, so a compressor bug cannot strike twice
- the reader checks every member's CRC-32 and length, which catches damage after writing (last
  time, zlib only noticed hundreds of lines after the damage)
- whatever is skipped is counted in the quality report and ends the segment, so the features warm
  up again and no label spans the hole

**Proof**

| Check | Result |
|---|---|
| Truncation audit | The recorded hour, replayed cut short at four points: of every row before each cut (20,688 to 85,452 rows, 26 features each), **none changed**, bit for bit. A planted centred 1-second return is caught |
| A second implementation | An independent vectorised version of all 26 features (merge-asof style searches and cumulative sums) agrees with the streaming engine to 1e-9 on a zero-intelligence market |
| Leaks on noise | On a market whose mid is a random walk, no feature and no model scores (below); a planted look-ahead does |
| A damaged recording | A flipped byte and a bad CRC-32 each cost exactly their second, start a new segment and are counted; a compressor that corrupts its output, once or at every level, is caught before anything is written |
| Mutation check | 6 planted bugs (a row that sees a frame 50 ms after it, order flow at the ask counted the wrong way, z-scores fitted on the rows being predicted, resent trades counted twice, features that run on across lost frames, a gzip member written unchecked): **all caught**. With Stages 3 and 4's, 21 of 21 |

**Results on an hour recorded from the exchange:** 12 bots trading three symbols, features every
100 ms, labels 1, 5 and 30 s ahead.

| Recording | |
|---|---|
| Length | 60 minutes, one connection, no gaps |
| Frames | 60,049, with 173,711 book updates and 654,154 trades |
| Size | 115.9 MB over the wire; 15.7 MB on disk in 3,471 gzip members, none failed a check and none damaged |
| Speed | parsed in 9.3 s; replayed through the feature engine in 8.7 s, over 400 times faster than real time, into 107,051 rows |
| Latency, exchange to recorder | median 29 ms, 99th percentile 64 ms, worst 1.0 s: mostly the feed's 50 ms batching |
| The market | average spreads of 12.0 to 13.7 bps; the mid moved in 65% to 72% of 100 ms steps |

The quality report found three things, one of them a flaw in my exchange:

| Found | What it was |
|---|---|
| **16,203 trades missing** (2.4%), in 801 gaps of 1 to 122 | Every gap ends in a frame carrying exactly 50 trades of that symbol. Between its 50 ms frames, the exchange's feed keeps at most 50 unsent trades a symbol and drops the oldest, so that a slow reader can never slow down matching. In a burst the tape is incomplete, and the trade-flow features undercount the busiest moments (live exactly as in research). The fix belongs in the exchange: sequence numbers on the feed, and a way to ask for what was missed |
| 90 book updates with one side empty | Moments when one side of a book was taken out completely. There is no mid then, so no feature row |
| 3 trades received twice | In the snapshot and again in the first update after it; kept once |

![What the order book and the trades say about the next move](docs/lob_signal.png)

- **The trades say more than the book.** One second ahead, the strongest feature is the last
  trade's price against the mid (IC 0.26, t 44): a trade at the ask is followed by a rise. Then
  come the trade imbalance over 1 to 30 s (0.19 to 0.28), the imbalance over 10 levels (0.10) and
  at the best quotes (0.07). 15 of the 26 features have |t| above 3
- **The book's information is used up within a second.** The imbalance at the best quotes sorts
  the next second's move almost perfectly in order, from −0.81 bps in its lowest tenth to
  +0.82 bps in its highest (left); five seconds ahead, the tenths are out of order. The microprice
  gets the direction right and the size wrong: regressing the mid's change on the microprice's
  offset from the mid gives a slope of 0.17 one second ahead and 0.09 at five, where 1 would make
  it the expected future mid
- **Seconds of momentum, then reversal.** Five seconds ahead, the trade imbalance over 5 and 30 s
  (0.32 to 0.37) and the last 1 to 5 s of returns (0.21 to 0.25) still predict more of the same.
  Thirty seconds ahead, the mid's distance from its 30-second mean (−0.26) and its 30-second return
  (−0.24) predict a partial reversal, while the last 1 to 5 s of trades still point onward (0.15 to
  0.21). That fits the bots: momentum traders chase trades for a few seconds, then fundamental
  traders, who know a hidden fair value, and mean-reversion traders pull the price back

![Walk-forward models, and their predictions against the spread](docs/lob_models.png)

| Model | 1 s ahead: IC | t | Hit rate | 5 s ahead: IC | t | Hit rate |
|---|---:|---:|---:|---:|---:|---:|
| Imbalance at the best quotes, no learning | +0.064 | 16.5 | 52.9% | +0.014 | 2.9 | 50.6% |
| Microprice, no learning | +0.061 | 14.6 | 52.9% | +0.010 | 2.1 | 50.6% |
| Ridge | +0.395 | 19.6 | 63.3% | +0.413 | 12.5 | 62.7% |
| LightGBM | +0.481 | 22.3 | 66.8% | +0.478 | 15.3 | 64.3% |
| MLP | +0.482 | 21.2 | 66.4% | +0.487 | 13.4 | 64.4% |

Walk-forward over the last 45 minutes: each model retrained every 5 minutes on the labels final by
then. The hit rate is the share of the mid's moves called in the right direction.

- **Learning adds a lot here.** The models score 0.40 to 0.49 and are positive in every one of the
  45 minutes, against 0.01 to 0.06 for the book's imbalance alone and at best 0.28 (1 s) and
  0.37 (5 s) for any single feature. LightGBM and the MLP beat ridge by 0.07 to 0.09: unlike
  Stage 4's daily data, there are interactions worth learning, and LightGBM kept 94 to 337 trees
  a fold
- **What they use is the trade flow.** LightGBM's largest SHAP values are the last trade against
  the mid and the trade imbalance over 1 to 30 s, then the mid's distance from its 30-second mean;
  the book's imbalance is not in its top six
- **On paper, the strongest 5-second predictions beat the spread.** Buying at the ask and selling
  at the bid costs a full spread, 12.8 bps a round trip on average. One second ahead nothing
  clears it: even LightGBM's strongest 1% earn 10.4 bps. Five seconds ahead, its strongest 20%
  earn 17.3 bps (4.3 after the spread), the strongest 10% 20.4 (7.3) and the strongest 1% 30.0
  (16.4)
- **That is not yet a strategy.** The thresholds are chosen on the whole hour; the price is the
  one seen on arrival, with no time for an order to reach the exchange; any size fills at the best
  quote; the trades overlap (5-second holds, picked from rows 100 ms apart); and the bots react to
  trades, mine included: the momentum traders that make trade flow predictive would chase my
  orders too. Stage 6 trades against the exchange live, where none of this can be assumed away
- **And it is one hour of 12 bots with simple rules.** The predictability is theirs, and a real
  market would compete it away. What this stage proves is the pipeline, also run on two synthetic
  markets of the same length whose answers are known:

| Market | Ahead | Strongest feature (t) | Features with \|t\| > 3 | Ridge IC (t) | LightGBM IC (t) |
|---|---|---|---:|---:|---:|
| Noise | 1 s | vwap_5s_bps (1.7) | 0 | −0.002 (−0.2) | +0.017 (1.3) |
| Noise | 5 s | depth_5 (−1.6) | 0 | +0.003 (0.1) | +0.018 (0.7) |
| Zero intelligence | 1 s | imbalance_1 (40.0) | 13 | +0.198 (21.1) | +0.200 (16.2) |
| Zero intelligence | 5 s | imbalance_1 (20.8) | 7 | +0.080 (7.0) | +0.014 (1.1) |

- On noise, nothing scores, neither a feature nor a model. On zero intelligence, the book's
  imbalance is the strongest feature, as it should be (with random orders, the thinner queue is
  simply more likely to be taken out first), and the models find it
- One miss: five seconds ahead on zero intelligence, LightGBM finds little (0.014, against ridge's
  0.080). With a weak signal, early stopping kept it to between 1 and 62 trees a fold (a median
  of 9)

The study is one script, [`scripts/lob_study.py`](scripts/lob_study.py): it parses, checks,
replays and audits the recording, runs every model walk-forward and both controls in about five
minutes, and logs every model to MLflow. `quantlab lob train` does the same for one model.

## Usage

```bash
pip install -e ".[dev,ml]"              # ml: LightGBM, PyTorch (the CPU build is enough) and MLflow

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

quantlab model train ridge                                  # walk-forward, retrained yearly: IC, backtest, MLflow run
quantlab model train lightgbm --top 6 --bottom 6 --save runs/gbm   # a long-short book; experiment saved
quantlab model train lstm --stride 5                        # train on every 5th date (the labels overlap anyway)
quantlab model validate lightgbm                            # the same model under four validation schemes
quantlab model runs                                         # every run so far, and the Sharpe luck alone would give

quantlab lob record --seconds 3600                          # record the exchange's market data feed for an hour
quantlab lob simulate zi --minutes 30                       # or a synthetic market: zi (zero intelligence) or noise
quantlab lob sessions                                       # every recording: length, frames, size, gaps
quantlab lob quality                                        # what the feed got wrong, what was missed, latency
quantlab lob ic                                             # each order-book feature against the mid, 1 to 30 s ahead
quantlab lob audit                                          # replay cut short at four points: no feature may change
quantlab lob train lightgbm --horizon 5                     # walk-forward on order books: IC, edge vs spread, MLflow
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

from quantlab.models import LSTM, LightGBM, PurgedKFold, WalkForward, cross_validate, walk_forward

experiment = walk_forward(LightGBM(), data, WalkForward(every=252, min_train=1260), features=signals)
experiment.score(data.frame["label"], 10)     # IC, Newey-West t, share of years positive, quartile spread
experiment.folds, experiment.importance       # one row per retrain; mean |SHAP| of each input
Backtest(panel, RankStrategy("prediction", top=6), signals=experiment.signals()).run()
cross_validate(LSTM(lookback=20), data, PurgedKFold(5, embargo=10), features=signals)   # purged k-fold

from quantlab.lob import evaluate
from quantlab.lob.features import FEATURES, FeatureEngine, dataset, replay
from quantlab.lob.recorder import Recorder
from quantlab.lob.store import LobStore

Recorder("ws://localhost:8080/ws", "data/lob").run(seconds=3600)   # raw frames, as received
session = LobStore("data/lob").load("20261203-232448")   # books and trades, parsed once and cached
samples = replay(session)                     # 26 features every 100 ms, from the same engine a live trader uses
lob = dataset(samples, horizon_s=5)           # the mid's change over the next 5 s, in bps
evaluate.ic_table(lob.frame, FEATURES, 5)     # IC with nothing centred on a future mean
walk_forward(LightGBM(), lob, WalkForward(every=3000, min_train=9000), features=samples[FEATURES],
             stride=10, scale="zscore")       # inputs scaled with each training window's own statistics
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
 dataset (Parquet + fingerprint) --> IC with Newey-West errors
        |
        v
 inputs ranked across the stocks each day; target ranks and uniqueness weights within each training window
        |
        v
 walk-forward: every 252 sessions, train on the labels whose whole horizon has ended, predict the next 252
        |      (purged k-fold with an embargo, and shuffled k-fold: only to measure the leak)
        +--> momentum | ridge | LightGBM | MLP | LSTM, early-stopped on a purged holdout, refit on the window
        |
        +--> MLflow (SQLite): parameters, data fingerprint, metrics, predictions, returns; the ledger of trials
        v
 out-of-sample predictions, as signals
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

 exchange WebSocket (every 50 ms, what changed: top 10 levels, up to 50 trades a symbol)
        |
        v
 Recorder: every frame as received, stamped on arrival; a gzip member per second, checked before
        |  it is written; files are .part until complete; reconnects with backoff, every gap recorded
        |                                                                     (or: synthetic markets)
        v
 LobStore: raw frames, CRC-checked --> books, trades (resent trades dropped) --> Parquet cache
        |               --> quality checks: crossed books, out-of-order levels, trade id gaps, stalls
        |               --> segments: a reconnection or an unreadable second ends one
        v
 FeatureEngine, one event at a time (replayed for research, fed live in Stage 6):
        |  book, order flow, trades and the mid's path; 26 features every 100 ms, windows in integers
        v
 labels: the mid 1, 5, 30 s later; walk-forward, inputs z-scored on each training window
        |
        v
 IC from causally scaled features, uncentred labels; edge against the spread; MLflow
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
| **Folds by date, purged and embargoed** | Labels over 21 days overlap, and stocks on the same date share its news, so shuffled rows put near-copies of the test labels in training. Folds are blocks of dates; training labels that overlap a test block are purged, and those starting just after it are embargoed. |
| **Walk-forward for every headline number** | Even purged k-fold scores 2010 with a model that has seen 2020. Walk-forward retrains every year on what was known then, as a live system would, so its predictions can be backtested. |
| **Train only on labels whose whole horizon has ended** | A triple-barrier label is known early when a barrier is hit, so near the edge, the known labels are the big moves. Each label carries `t1` (known) and `end` (horizon over); training, purging and early stopping use `end`. The truncation audit caught the first version. |
| **Inputs ranked across the stocks each day** | The model compares stocks on the same day. Ranks have the same scale in 2003 and 2025, a missing value sits in the middle, and outliers cannot dominate (Gu, Kelly and Xiu 2020). |
| **Target ranks and weights from each training window** | Ranking the target or computing uniqueness over the whole dataset would use labels that end in the future, so each retrain computes them from its own rows. |
| **Early stopping on a purged holdout, then a refit** | The most recent 20% of a window decides when to stop, for a fit on rows that end before it; the whole window is then refit with that many trees or epochs. |
| **Fixed-shape prediction batches** | Matrix kernels round differently by shape, so a network's score for a row depended on which rows were scored with it. One batch shape makes every prediction reproducible bit for bit. |
| **Small networks, on the CPU** | A few thousand weights suit a signal this weak and train in seconds; with a fixed seed a CPU run reproduces exactly, and CI trains every model. |
| **Record raw frames, parse later** | The recorder writes exactly what came over the wire, stamped with its arrival time. Books, trades and features are a cache derived from it, so a parser bug is fixed by re-running, and a quality check can always look at the original. |
| **Files written under a temporary name** | A file is `.part` until it is complete, synced to disk and renamed. A reader knows a finished file from one cut off by a crash, and reads the cut-off one up to its last complete line. |
| **A gzip member per second, checked twice** | The first recording lost 17.5 minutes to two damaged spots, because a compressed stream cannot be read past damage. Now each second is a member of its own, checked by decompressing it before it is written and by its CRC-32 when it is read: damage costs a second, not the rest of the file. |
| **Receive time, not exchange time** | A strategy can only act on data once it has arrived. Features are stamped when the frame arrived, so latency is in the data, not assumed away. |
| **One streaming feature engine** | Research replays the recording through the same code a live trader will run, so the two cannot disagree. An independent vectorised implementation in the tests checks it. |
| **Window sums in integers** | Shares, ticks and half-ticks squared: a running sum over an hour of updates is exact, so a feature never depends on how long the engine has been running. |
| **A 30-second warm-up after every connection or lost second** | The longest window needs 30 seconds of data. Rows are not produced until it is full, and a reconnection or an unreadable stretch starts it again: a window across missing data would be wrong without saying so. |
| **z-scores fitted per training window** | With three symbols, ranks across them mean little; the question is each symbol's own next move. Each retrain scales the inputs and target with its own rows' statistics, so no fold sees the scale of the future. |
| **Nothing centred on a future mean** | Correlating within each minute centres the feature on the minute's mean, which holds the minute's future, and makes lookback features look mean-reverting on a random walk. Features are scaled with earlier rows only, labels are not centred. |
| **Controls with known answers** | A noise market (nothing to predict) and a zero-intelligence market (the book's own mechanics predict the next move) go through the same pipeline: a leak shows up in the first, a broken pipeline in the second. |
| **MLflow as the ledger of trials** | Every run is recorded with its parameters, data fingerprint, metrics and returns, in a SQLite store. The deflated Sharpe counts them all, so the best of many tries is judged as one of many. |

## Testing

**172 tests** (plus a live Yahoo test, run with `pytest -m network`), run on every push by GitHub Actions:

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
- **Models:** no purged or walk-forward training label overlaps its test block, with or without an
  embargo or a rolling window; on random walks, shuffled k-fold finds a strong signal and the honest
  schemes find none; ranks and uniqueness weights by hand; ridge against weighted least squares; a
  planted nonlinear signal that only LightGBM and the MLP find, and a lagged one that only an LSTM
  with a long enough window finds; the truncation audit for all four learned models, bit for bit,
  with triple-barrier labels and a halt across a retrain; save and load, MLflow tracking, the CLI
- **Order books:** the recorder against a local WebSocket server that drops the first connection:
  every frame recorded once, in order, with its connection number, the gap logged, files rotated
  and renamed; a file cut off by a crash at any byte reads back as a prefix of what was written,
  never junk; a damaged member and a member with a bad CRC-32 each cost exactly their second and
  start a new segment; a compressor that corrupts its output (once, or every time at a level) is
  caught before anything is written; resent trades kept once; a planted example of each of the
  eleven feed problems found; features by hand (spread, imbalance, microprice, order flow, trade
  flow, returns, volatility, timers) on a hand-made session; the streaming engine against an
  independent vectorised implementation, all 26 features to 1e-9; the truncation audit clean, and
  catching a planted centred return; a reconnection or a lost stretch restarts every window, and
  no label reaches across either; z-scores fitted on training rows only (rewriting the last fold's
  inputs changes no earlier prediction); on a noise market no feature or model scores, while the
  planted look-ahead does; on a zero-intelligence market the imbalance and the microprice predict
  the next second, and a walk-forward ridge learns it; the CLI

## Roadmap

| Stage | | |
|---|---|---|
| 1 | Data layer: point-in-time Parquet store, DuckDB SQL, adjustment, quality checks | ✅ |
| 2 | Feature pipeline and labelling, with tests that no feature sees the future | ✅ |
| 3 | Event-driven backtester: fees, slippage, latency; Sharpe, drawdown, deflated Sharpe | ✅ |
| 4 | Models (baseline, LightGBM, PyTorch) with walk-forward and purged cross-validation, MLflow | ✅ |
| 5 | Exchange recorder and order-book features (microprice, imbalance) | ✅ |
| 6 | Live trading client against the exchange, risk controls, dashboard | |
| 7 | Results write-up and demo | |
