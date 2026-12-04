[quantlab](../README.md) · Previous: [Stage 6, live trading](stages/6-live-trading.md)

# Results

The project asked one question: can a model predict short-term price moves well enough to trade on
them, and can that be shown without fooling myself? Each stage was built so that one of the usual
ways of fooling yourself fails loudly: data revised after the fact, features that peek, fills at
prices already seen, validation that leaks, and a live system that quietly differs from its
research. The answer has two halves.

## Daily data: an honest no

Stages 1 to 4 use 26 years of daily bars for 24 large US stocks and SPY, from Yahoo Finance.

- **The data can be trusted, after some work.** Yahoo's "unadjusted" prices turned out to be
  split-adjusted already (it reports AAPL's close on 28 August 2020 as $124.81; AAPL closed at
  $499.23), so the store rebuilds the as-traded prices and adjusts them at query time. The result
  matches Yahoo's own adjusted close to about one part in a million on 24 of 25 symbols, and the
  25th exposed a vendor error: a phantom Coca-Cola dividend dated 12 September 2001, when US
  markets were closed. ([Stage 1](stages/1-data.md))
- **The features provably cannot see the future.** Cutting the history short at 8 dates changes
  none of 25.2 million feature values. On random walks the largest |t| among the features is 2.3,
  while a label entered one bar early scores t = 49. Two known effects appear in the real data:
  short-term reversal (yesterday's return against the next week's: IC −0.013, t = −3.8) and
  momentum (IC +0.024, t = 3.4). ([Stage 2](stages/2-features.md))
- **The backtests charge for everything, then deflate.** Momentum makes 18.8% a year with a Sharpe
  ratio of 0.88 after every cost, against SPY's 8.9% and 0.54. Weekly reversal, a real effect,
  loses 5.6% a year once it pays for turning its book over 37 times a year. And momentum is the
  best of 80 strategies tried: luck alone would give the best of 80 a Sharpe ratio of 1.16, so its
  deflated Sharpe ratio is 0.08. ([Stage 3](stages/3-backtester.md))
- **The models find something, and it is mostly survivorship.** Validated walk-forward, every
  learned model beats momentum's IC (0.021 to 0.035, against 0.014). But long only, none beats
  equal weight on risk (Sharpe 0.84 to 0.87, against 0.85), and long-short, the best book, the
  MLP's, has a deflated Sharpe ratio of 0.54 among 12: no better than the best of 12 tries with no
  skill. The signal fades (the ensemble's IC averaged 0.044 from 2006 to 2015, and 0.021 since),
  and what the models learned is the bias Stages 2 and 3 had already found: among today's large
  caps, the volatile, less traded names of 2006 are the ones that grew. ([Stage 4](stages/4-models.md))

The most useful result of this half is a measured negative. Under shuffled k-fold
cross-validation, an overfit LightGBM shows a Sharpe ratio of 3.9; validated walk-forward, the same
model loses money (−0.16). Every headline number in the project is walk-forward.

## Order books: a real edge, in a market I built

Stages 5 and 6 use my own [exchange](https://github.com/ramp02/low-latency-exchange), where 12
trading bots (market makers, momentum and mean-reversion traders, fundamental traders with a hidden
fair value, and noise traders) trade three symbols.

- **An hour of order books predicts the next 5 seconds.** From 60,049 recorded frames, LightGBM on
  26 features predicts the mid's move 5 s ahead with an out-of-sample IC of 0.478 (t 15.3), and
  calls the direction right 64.3% of the time. On a noise market the same pipeline finds nothing.
  The strongest predictions beat the spread on paper. The recording also exposed a flaw in the
  exchange: in bursts, its feed had dropped 16,203 trades (2.4%). ([Stage 5](stages/5-order-books.md))
- **Traded live, it held up.** On a market the model had not seen (the bots on another seed), the
  live IC was 0.470, and the trader made +592.07 over 398 round trips: 9.7 bps a trip after costs.
  The same strategy on paper, on the same market data, made 0.9 bps a trip more, which is what
  latency, misses and slippage cost a 5-second strategy. Every run audits itself: all 1,848,028
  feature values computed live equal a replay of the frames the trader saw, bit for bit, and 879
  of 879 fills match the exchange's ledger. ([Stage 6](stages/6-live-trading.md))
- **The trader found a fault in the exchange, which was then fixed.** 64 of 842 orders took more
  than 50 ms to be acknowledged, up to 1.04 s, because the exchange stopped matching for 0.4 to
  1.8 s about 9 times a minute. The cause was Windows holding the journal's write to the hard disk,
  and the exchange now journals through a memory-mapped file
  ([the investigation](https://github.com/ramp02/low-latency-exchange/blob/main/docs/BENCHMARKS.md#4-a-pause-the-trading-bots-found)).
  On the rerun no order took more than 50 ms, the live IC was 0.458, and the trader made +550.88
  over 403 round trips, 8.8 bps a trip, 1.1 bps behind paper, with every check passing again.

The GIF on the front page is a 4-minute run of `quantlab live demo`, which anyone with Java can
repeat. Four minutes is too short to measure an edge, but the same three checks run on it.

## What the numbers do not show

- **The market is 12 bots with simple rules.** The order-book edge is the bots' predictability:
  momentum traders chase trades for a few seconds, then fundamental and mean-reversion traders
  pull the price back. A real market, full of traders looking for exactly this, would compete it
  away. What carries over is the pipeline, and its controls show that it finds nothing where there
  is nothing (a noise market) and finds what is there (a zero-intelligence market).
- **Two 40-minute runs, and one hour of training.** 398 and 403 round trips, with a standard error
  of 1.1 to 1.2 bps a trip in each run: the edge is clearly positive, but its size is known only
  roughly, and only for this mix of bots.
- **No fees, one laptop.** The exchange charges no fees, and the trader, the exchange and the bots
  all ran on one laptop, so the latencies are a loopback's. The trader was under 0.1% of the
  volume, but the momentum bots chase its trades too, and paper trading cannot see that.
- **Survivorship in the daily data.** The universe is 24 companies that are large today. Free data
  has no delisted stocks, so every daily result carries the bias; it is stated, not hidden, and the
  daily models' apparent edge is mostly this bias.
- **Statistics, not certainty.** On random walks, the Newey-West t-statistics come out about 1.2
  times too large, and each result is one sample of history.

## What I would do next

- **Daily data with delisted stocks** (CRSP, for example), to see what is left of the daily
  signal without survivorship
- **A market that fights back:** bots that adapt, or replayed real order books, and many runs over
  different seeds, to put an interval on the live edge rather than a point
- **Resting orders:** they earn the spread instead of paying it, but need a model of their place
  in the queue, and fees to go with them
- **Sequence numbers on the exchange's feed,** and a way to ask for missed trades, so that bursts
  no longer leave holes in the tape (Stage 5)
- **An incremental dashboard:** each draw rebuilds every table from every event, so drawing grew
  from 0.18 s to 0.91 s over 40 minutes; it runs off the trading thread, but it will not scale
- **Retraining while trading,** walk-forward as in research, so a long run keeps up as the market
  drifts

## Where each number on the front page comes from

| Number | Source |
|---|---|
| About one part in a million on 24 of 25 symbols; the phantom dividend | [Stage 1](stages/1-data.md), checked on every download |
| 39 features; 25.2 million values unchanged; largest \|t\| 2.3; t = 49 | [Stage 2](stages/2-features.md) |
| Momentum: 18.8% a year, Sharpe 0.88 | [`backtests.csv`](backtests.csv) |
| Deflated Sharpe ratio 0.08, the best of 80 | [`backtest_sweep.csv`](backtest_sweep.csv) |
| A Sharpe ratio of 3.9 under shuffled k-fold, negative walk-forward | [`model_validation.csv`](model_validation.csv) |
| Models' IC 0.021 to 0.035 | [`model_results.csv`](model_results.csv) |
| IC 0.478 (t 15.3), the direction right 64.3% of the time | [`lob_models.csv`](lob_models.csv) |
| 16,203 trades dropped by the feed | [`lob_quality.csv`](lob_quality.csv), by symbol |
| +592.07 over 398 round trips, 9.7 bps a trip; 879 of 879 fills | [`live_summary.csv`](live_summary.csv) |
| 8.8 bps a trip on the rerun | [`live_rerun/live_summary.csv`](live_rerun/live_summary.csv) |
| Within 1.1 bps of paper | [`live_comparison.csv`](live_comparison.csv) (0.9) and [`live_rerun/live_comparison.csv`](live_rerun/live_comparison.csv) (1.1) |
| Pauses of up to 1.8 s in the exchange | [Stage 6](stages/6-live-trading.md), by the exchange's own clock |
| 31 planted bugs, all caught | [`scripts/mutation_check.py`](../scripts/mutation_check.py) |
| 213 tests | `pytest`, run by CI on every push |

---

[quantlab](../README.md) · Previous: [Stage 6, live trading](stages/6-live-trading.md)
