[quantlab](../README.md)

# Testing

**213 tests** (plus a live Yahoo test, run with `pytest -m network`), run on every push by GitHub
Actions, on Python 3.10 with pandas 2 and on Python 3.12 with pandas 3:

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
- **Live trading:** the order protocol against the specification's own example, every reply
  decoded, and a byte stream cut back into frames; live features equal to a replay, to the last
  bit, on a market with an unreadable frame, a reconnection whose snapshot resends trades and a
  repeated frame (and different without the resent-trade filter); each pre-trade limit refusing
  what it should, exits never blocked by limits on entries, the order-rate token bucket, and
  drawdown, loss and reject halts; the trader on hand-made quotes: entering, holding and exiting at
  the right prices, a 21 bps signal against a 20 bps spread and a 2 bps margin left alone while 22
  bps trades, exits retried and then sent at market, a stop-loss, a drawdown halt that flattens
  and stops, a halt between grid steps flattening at once, stale or late data blocking entries but
  not exits, lost market data flattening; on
  paper, an oracle makes money and a model that knows nothing never trades; a saved model
  predicting exactly what the fitted one did, one row at a time and in a batch, and a model built
  for other features refused; a fake exchange speaking the binary protocol and a fake market data
  feed, traded end to end (every order logged, every fill in the fake ledger, no feature different
  from the replay); a lost order connection and a burst of rejects halting the trader; a disk
  failing under the writer's thread halting it too; the dashboard drawn on its own thread, refusing
  a snapshot while busy; pauses timed whatever their cause; the 1 ms timer always given back; the
  `quantlab live run` command itself against the fakes, a test written after it caught a real bug;
  a report on a run that ended within its warm-up saying so; and paper trading over the training
  hour only where the model's walk-forward record is on the machine (the shipped model has none)
- **Demo:** `quantlab live demo` with stand-ins for the exchange, the bots and the trader: its
  steps in order, the report on the trader's run even when the run fails, the journal deleted and
  the ledger kept, an exchange that does not start (its log shown, nothing else started), a port
  already in use, what is missing said in words (a run too short to finish its warm-up among it),
  and nothing left running at the end, even when the exchange runs behind a launcher that starts
  the real program as its child (as `java` can on Windows: the first real demo left the exchange
  running); the model shipped in the repository loads and predicts
