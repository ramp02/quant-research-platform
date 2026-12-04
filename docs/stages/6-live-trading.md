[quantlab](../../README.md) · Previous: [Stage 5, order books](5-order-books.md) · Next: [the results](../RESULTS.md)

# Stage 6: trading it live against my exchange

Stage 5 found that the order book and the trade flow predict the next five seconds, and that the
strongest predictions beat the spread on paper. This stage trades them: a client that connects to
my [exchange](https://github.com/ramp02/low-latency-exchange) like any other participant, decides
every 100 ms, sends real orders over the exchange's binary protocol, and is then held to account
against everything that could disagree with it: a replay of the market data it saw, the same
strategy on paper, and the exchange's own ledger.

**The trader**
- **Model.** `quantlab live train` scores the model walk-forward first, exactly as in Stage 5, and
  uses those out-of-sample predictions twice: to decide whether it is worth running at all, and to
  **calibrate** it, a least-squares line from prediction to the mid's move in basis points, so a
  prediction can be compared with the spread it would pay. Only then is it fitted on every row.
  It is saved as JSON plus LightGBM's own text format: no pickle, so loading a model cannot run
  code, and a model trained on a different feature list (checked by a fingerprint) is refused
- **Features.** The live trader runs Stage 5's streaming feature engine on every frame as it
  arrives. Research and trading share one implementation, and every run checks the claim on
  itself: each feature value computed live is compared with a replay of the frames it recorded,
  and must be equal to the last bit
- **Strategy.** Every 100 ms, for each symbol: if the expected move clears the spread plus a 2 bps
  margin, buy or sell 10 shares with an immediate-or-cancel order up to 3 bps through the quote;
  hold for the model's horizon (5 s), longer while the signal still agrees; get out with an
  immediate-or-cancel order at the quote, retried, and at market after three misses. Only
  immediate-or-cancel orders: a resting order would carry queue risk the model knows nothing
  about, and every order either trades at once at a price the trader chose or is gone
- **Risk.** Before every order: size, a price collar around the mid, position and gross exposure
  (counting orders still in flight), stale market data, a decision that came too late, orders in
  flight, and an order-rate token bucket. Getting out is never blocked by a limit on getting in.
  While trading: a stop-loss per position, drawdown and loss limits, and a burst of rejects each
  halt the trader, which then flattens at market and stays halted. Losing the market data
  flattens; losing the order connection halts (the exchange cancels a client's orders when it
  disconnects); a failed disk halts too, because a trade that is not recorded did not happen
- **Record.** Every decision, order, acknowledgement, fill and pause is logged as a line of JSON in
  gzip members, one a second, like the market data, which the run records too (in Stage 5's
  format, so it can be replayed). Nothing listens on a port: the trader is a client, and its
  dashboard is a file

**The trading thread only trades.** The first runs decided late. A decision is due at every 100 ms
grid time, and the risk checks refuse an entry decided more than 100 ms after it. In a 2-minute
smoke run the decision lag, from the grid time to the decision, had a median of 4.8 ms, but 40 of
the 900 grid steps were more than 100 ms late, the worst by 0.87 s. Timing each suspect found four,
all on the trading thread:
- every 5 s, the dashboard rebuilt its tables from every event so far: about 50 ms of CPU, growing
  with the run
- a full garbage collection took about 50 ms, and stops every thread while it runs
- the recorder compressed and wrote a gzip member every second, and synced each file as it rotated
- on Windows a timed wait ends on a tick of the system timer, every 15.6 ms by default: a 12 ms wait
  overshot by a median of 4.7 ms (0.85 ms with a 1 ms timer)

So the trading thread now only trades. Writer threads compress and write the files (the same files
as before). A painter thread draws the dashboard from a snapshot: copying the event lists takes
microseconds, because a logged event never changes, and a refresh is skipped while the painter is
still busy. `gc.freeze()` after start-up leaves the libraries and the model out of every
collection. While trading, the timer runs at 1 ms (`timeBeginPeriod`, always given back) and the
interpreter's switch interval is 1 ms instead of 5, so a busy painter hands the lock back quickly.
Every pause of 10 ms or more that is left is logged with its cause: a garbage collection (timed
with `gc.callbacks`), a slow callback, or a wait that ended late.

| Decision lag | Before: a 2-minute smoke run | After: the 40-minute run |
|---|---:|---:|
| Grid steps | 900 | 23,698 |
| Median | 4.8 ms | 1.8 ms |
| 99th percentile | 604 ms | 4.7 ms |
| 99.9th percentile | 784 ms | 13.6 ms |
| Worst | 874 ms | 38 ms |
| More than 20 ms late | 55 | 5 |
| More than 100 ms late (no entry allowed) | 40 | 0 |

What is left, over 40 minutes: 157 moments when a callback or a wait on the trading thread took
10 ms or more (a median of 15 ms, the longest 101 ms), and garbage collections of at most 35 ms.
Only a fifth of those moments overlap a dashboard draw, so the painter is not their main cause; the
next suspect is the operating system's scheduling, on a laptop also running the exchange and its
12 bots. Drawing the dashboard does grow with the run, from a median of 0.18 s in the first ten
minutes to 0.91 s in the last, because each draw rebuilds every table from every event: off the
trading thread that no longer shows in the decisions, but an incremental dashboard is the next step.

**What the trader found in my exchange.** The median order was acknowledged in 0.56 ms (from the
send to the reply, through the loopback, the exchange and the reader thread), and 90% within
2.0 ms, but 64 of the 842 orders took more than 50 ms, up to 1.04 s. Not because of the trader:
its decisions were on time throughout, and 58 of those 64 came while the market data had gone
silent too. The exchange's own clock shows why: about 9 times a minute, nothing traded for 0.4 to
1.8 s, and then a backlog traded at once (after one silence of 749 ms, 115 trades within 5 ms). Of
the 56 orders the trader sent during such a pause, 53 were answered only when trading resumed,
within 30 ms of it: the orders had reached the exchange, which was not processing them. It is not
garbage collection: the exchange ran with the JVM's GC and safepoint logging, and none of its
pauses during the run (the longest 23 ms) overlapped a slow acknowledgement. And it is not the
trader: the hour recorded for Stage 5, with only the bots trading, has the same pauses, 11 a
minute.

![Decision lag before and after, and slow acknowledgements against a silent feed](../live_latency.png)

**Fixed in the exchange, then run again.** Java Flight Recorder found the cause: the exchange's
sequencer writes every batch to its journal before the batch is matched, and with the journal on
the laptop's hard disk, Windows sometimes held that small write for over a second. The exchange
now copies each batch into a memory-mapped journal, and a background thread does all the waiting
for the disk ([the investigation](https://github.com/ramp02/low-latency-exchange/blob/main/docs/BENCHMARKS.md#4-a-pause-the-trading-bots-found)).
Then the same run again, against the fixed exchange: the same model, strategy, limits and bot seed,
for 40 minutes, with a fresh journal and ledger on the same hard disk.

| | The 40-minute run, before the fix | The rerun, after the fix |
|---|---:|---:|
| Orders acknowledged in more than 50 ms | 64 of 842 | **0** of 837 |
| Slowest acknowledgement | 1.04 s | **4.5 ms** |
| 90th and 99th percentile acknowledgement | 2.0 ms and 730 ms | 1.0 ms and 2.4 ms |
| Times nothing traded for 0.4 s or more, by the exchange's clock | 371, up to 1.8 s | **none**; the longest gap between trades was 96 ms |
| Entries refused for stale market data | 10 | 0 |
| Decision lag, 99th percentile (the trader's own) | 4.7 ms | 4.9 ms |

The median acknowledgement stayed at 0.56 ms: the fix removed the tail, and the trader's own timing
did not change. Every check passed on the rerun too: all 1,848,600 live feature values equal their
replay, the predictions match to 0.0, 888 of 888 fills match the exchange's ledger, and no event
was lost. It made +550.88 over 403 round trips, 8.8 bps a trip against 9.7, well inside the noise
(the standard error is 1.1 to 1.2 bps a trip in each run; the same seed does not give the same
market, because the bots react to timing and to the trader's orders). Live trailed paper on its own
market data by 1.1 bps a trip, against 0.9 before, so the pauses had cost a 5-second strategy very
little. The rerun's tables are in [`docs/live_rerun`](../live_rerun).

**Proof**

| Check | Result |
|---|---|
| Features: live against a replay | Every value the trader computed live, 1,848,028 of them (26 features in each of 71,078 rows: three symbols every 100 ms), compared with a replay of the frames it recorded: **none differ**, to the last bit, and no row is on one side only |
| Predictions | The saved model, run again on the replayed features: the largest difference from the 71,078 live predictions is **0.0** |
| Fills against the exchange's ledger | **879 of 879** fills matched the exchange's SQLite ledger by trade id, with price, quantity, side and order id; none missing on either side; cash +592.07 on both. The exchange's own leaderboard, computed from its ledger, agrees: +592.07 over 879 fills |
| The record | No event lost and no write failed; the run ended flat |
| Mutation check | 10 planted bugs in the live code (a grid step that sees the frame after it, a resent trade counted twice, paper fills at the mid, cash booked the wrong way, a halt that does not flatten, an exit that never goes to market, buying more counted as getting out, stale data checked in the wrong unit, a failed disk unnoticed, the dashboard's path hidden by its module's name): **all caught**. With the earlier stages', 31 of 31. The first run missed the halt: the next grid step flattened anyway, so a test now checks that a halt between grid steps gets out at once |

**Results: 40 minutes against the exchange's 12 bots**, trading three symbols, on a market the
model had not seen: the bots ran with a different random seed from the hour it was trained on.

| | |
|---|---|
| Predictions | 71,078, for three symbols every 100 ms: IC **0.470** (t 16.1) against the mid's move 5 s later, where walk-forward on the training hour gave 0.478; the direction right 64.5% of the time |
| Calibration | in each tenth of the predictions, the mid moved within 3 bps of the move expected |
| Orders | 842, all immediate-or-cancel: 415 entries, 96% filled; 427 exits, 93% filled in full, 14 of them stop-losses; none needed the market order |
| Round trips | 398, held 6.1 s on average |
| P&L | **+592.07** on 10 shares a trade: **9.7 bps a trip** (standard error 1.2), and 64% of trips made money |
| Latency | grid time to order sent: median 2.9 ms, 99th percentile 9.5 ms; order to acknowledgement: median 0.56 ms (above) |
| Risk | no halt; 10 entries refused, all for stale market data during the exchange's pauses |

| Same model, same strategy | Round trips | P&L | Per trip, bps | Made money | The mid's move, bps | Cost to get in, bps | Cost to get out, bps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Paper, the training hour (out-of-sample predictions) | 441 | +547.40 | 8.87 | 61% | 21.30 | 6.00 | 6.43 |
| Paper, this run's market data | 398 | +639.20 | 10.62 | 63% | 23.19 | 6.16 | 6.41 |
| **Live** | 398 | **+592.07** | **9.73** | 64% | 23.10 | 6.76 | 6.61 |

Paper fills every order at the quote the trader saw when it decided, with no latency, queue or
misses: the upper bound. Per trip, the P&L is the mid's move from the decision to enter to the
first decision to exit, less the cost to get in and the cost to get out, each measured from the
mid when its decision was made.

![Live against paper, and where each trip's edge went](../live_trading.png)

- **The model held up on a market it had not seen.** Its IC fell from 0.478 to 0.470, and its
  strongest predictions still beat the spread: the top 10% were followed by a move of 20.2 bps
  against a 13.1 bps spread, as on paper in Stage 5 (20.4)
- **Live made 0.9 bps a trip less than paper on the same market data**, and the decomposition says
  where: 0.6 bps more to get in (entries paid 0.61 bps beyond the quote seen, on average), 0.2 bps
  more to get out, and nothing on the move (23.1 bps against 23.2): on a 5-second horizon, the
  time to decide and to be answered cost almost nothing, even with the exchange's pauses
- **Most of each move goes on the spread.** The mid moved 23 bps the trade's way on average, and
  getting in and out cost 13.4, about one spread. There is an edge only because the strategy waits
  for the rare predictions large enough to pay for it
- **What this does not show.** One 40-minute run against 12 bots with simple rules: the
  predictability is theirs, and a real market would compete it away. The trader was under 0.1% of
  the volume, so its own impact is small, but the momentum bots chase every trade, its own
  included, and paper cannot see that. There are no fees, and everything ran on one laptop, so the
  latencies are a loopback's

**Why the dashboard is a file.** A web dashboard means a server: a process listening on a port of
the machine it runs on. This one is a single HTML file, rewritten every 5 s under a temporary name
and renamed (a browser never reads half a page), which reloads itself. Its charts are inline SVG
with a few lines of script for the hover read-out, so it needs no network and no chart library,
and after the run the same page is the report: `quantlab live report` rebuilds it from the event
log, with every table above.

![The dashboard at the end of the 40-minute run](../live_dashboard.png)

The run: the exchange's jar on a fresh journal and ledger, its bots with
`python bots/run_bots.py --seconds 2520 --seed 11`, and
`quantlab live run 20261203-232448-lightgbm-5s --minutes 40 --ledger <the exchange's ledger.db>`.
Then `quantlab live report <run> --out docs` writes every table here, and
[`scripts/plot_live.py`](../../scripts/plot_live.py) draws the charts. The rerun used the same commands,
with the exchange built at [`4ab223c`](https://github.com/ramp02/low-latency-exchange/commit/4ab223c),
and `--out docs/live_rerun`.

---

[quantlab](../../README.md) · Previous: [Stage 5, order books](5-order-books.md) · Next: [the results](../RESULTS.md)
