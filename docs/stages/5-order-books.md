[quantlab](../../README.md) · Previous: [Stage 4, models](4-models.md) · Next: [Stage 6, live trading](6-live-trading.md)

# Stage 5: order books recorded from my exchange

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

![What the order book and the trades say about the next move](../lob_signal.png)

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

![Walk-forward models, and their predictions against the spread](../lob_models.png)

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

The study is one script, [`scripts/lob_study.py`](../../scripts/lob_study.py): it parses, checks,
replays and audits the recording, runs every model walk-forward and both controls in about five
minutes, and logs every model to MLflow. `quantlab lob train` does the same for one model.

---

[quantlab](../../README.md) · Previous: [Stage 4, models](4-models.md) · Next: [Stage 6, live trading](6-live-trading.md)
