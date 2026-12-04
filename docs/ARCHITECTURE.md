[quantlab](../README.md)

# Architecture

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

 quantlab live run: a client of the exchange, listening on nothing
        |  market data WebSocket --> Recorder (the run records its own session) --> FeatureEngine
        |  every 100 ms: model --> expected move in bps --> strategy --> pre-trade risk checks
        |  orders over TCP (binary protocol, immediate-or-cancel) <-- replies, stamped as they arrive
        |
        |  trading thread: frames, features, decisions, orders, and nothing else
        |  writer threads: market data and the event log, a gzip member a second
        |  painter thread: dashboard.html every 5 s, drawn from a snapshot
        v
 quantlab live report: replay (features equal to the last bit) | paper on the same frames
                       | the exchange's SQLite ledger (every fill, by trade id) | dashboard, CSVs

 quantlab live demo: each part a process of its own
        |  the exchange's jar on a fresh journal and ledger --> waits for its two ports
        |  its 12 bots --> 5 s to make a market --> quantlab live run with models/lightgbm-5s
        v
 quantlab live report --> every process stopped, with whatever it started --> ports checked free
        --> the journal deleted, the ledger and logs kept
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
| **A client, never a server** | The trader connects out to the exchange's order port and market data feed and listens on nothing. Its dashboard is a file, so nothing is served. |
| **Immediate-or-cancel orders only** | Every order trades now, at a price the trader chose, or disappears. There is no resting order to lose track of and no queue position to model: the position is always what the fills say, and paper and live can be compared. |
| **Predictions calibrated to basis points** | A least-squares line fitted on the walk-forward predictions turns the model's output into an expected move in basis points, which can be compared with the spread it would pay. |
| **Models saved as text** | JSON plus LightGBM's own text format: loading a model cannot run code (no pickle), and a model trained on other features is refused by a fingerprint. |
| **Getting out is never blocked** | An order that only reduces a position skips the halt, freshness, position and exposure checks. A halt flattens at market and stays halted until a person looks. |
| **The trading thread only trades** | Disk writes, compression and the dashboard run on threads of their own; start-up objects are frozen out of the garbage collector; Windows is asked for a 1 ms timer. Every remaining pause is logged with its cause. |
| **Audited three ways after every run** | A replay of its own recording (every feature equal to the last bit), the same strategy on paper over the same frames, and the exchange's ledger (every fill matched by trade id). |
| **A demo that stops whole process trees** | On Windows the `java` command can be a launcher that runs the real Java as its child, and the first demo stopped only the launcher, leaving the exchange running. The demo now ends each process with everything it started (`taskkill /T`), then checks that the exchange's ports are free and says so if they are not. |
| **A model in the repository** | The demo trades a model trained on Stage 5's hour, 350 KB of JSON and LightGBM text, so it runs without recording and training first. A test loads it on every push: a change to the features would make the trader refuse it, and the test says so first. |
