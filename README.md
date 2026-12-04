# quantlab: ML Trading Research Platform

[![CI](https://github.com/ramp02/quant-research-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/ramp02/quant-research-platform/actions/workflows/ci.yml)
![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A research platform for learning to predict short-term price moves, proving the strategy in a
backtest that cannot see the future, and then trading it live against my own
[low-latency exchange](https://github.com/ramp02/low-latency-exchange).

![The live trader's dashboard during a 4-minute demo run](docs/demo.gif)

*`quantlab live demo` on my laptop: the exchange, its 12 trading bots and the live trader in a
4-minute run, shown about 14 times faster from the end of the trader's 30 s warm-up. The dashboard
is a file that the trader redraws every 5 s.*

> **Status:** complete. Seven stages, from a point-in-time data layer to a model that trades live
> against the exchange and audits itself after every run, and [the results](docs/RESULTS.md).

## Results at a glance

The two halves of the project give opposite answers, and both are reported as found.

- **Daily stock data: no edge that survives honest testing.** On 26 years of 24 large caps, the
  models' predictions are real but weak (IC 0.021 to 0.035) and mostly learn survivorship. None
  beats equal weight on risk, and no long-short book does better than the best of 12 tries with no
  skill would.
- **Order books, 5 seconds ahead: a real edge, in a simple market.** LightGBM on 26 order-book
  features predicts the mid's move with an out-of-sample IC of 0.478. Traded live against the
  exchange in two 40-minute runs, it made 9.7 and 8.8 bps a round trip after costs, within 1.1 bps
  of the same strategy on paper. The market is 12 bots with simple rules, and a real one would
  compete this edge away.

| Stage | What it builds | What it found |
|---|---|---|
| [1. Data](docs/stages/1-data.md) | Point-in-time Parquet store, adjustment in DuckDB SQL, quality checks | Adjusted prices match Yahoo's to about one part in a million on 24 of 25 symbols; the 25th exposed a phantom dividend in Yahoo's Coca-Cola history |
| [2. Features](docs/stages/2-features.md) | 39 causal features and four kinds of label | 25.2 million values unchanged when the future is cut off; on random walks the largest \|t\| is 2.3, and a label one bar early gives t = 49 |
| [3. Backtester](docs/stages/3-backtester.md) | Event-driven: fills at the next open, commission, spread, impact, borrow; deflated Sharpe | Momentum makes 18.8% a year, Sharpe 0.88 after every cost, yet as the best of 80 strategies its deflated Sharpe ratio is 0.08 |
| [4. Models](docs/stages/4-models.md) | Ridge, LightGBM, MLP and LSTM; walk-forward and purged cross-validation; MLflow | Shuffled k-fold turns an overfit model into a Sharpe ratio of 3.9; validated walk-forward, the same model loses money |
| [5. Order books](docs/stages/5-order-books.md) | A recorder for the exchange's feed; 26 features from one streaming engine | IC 0.478 (t 15.3) 5 s ahead, the direction right 64.3% of the time; 16,203 trades the exchange's feed had dropped |
| [6. Live trading](docs/stages/6-live-trading.md) | A trader on the exchange's binary protocol, with risk checks and a self-audit | +592.07 over 398 round trips; 879 of 879 fills match the exchange's ledger; pauses of up to 1.8 s in the exchange, found and then fixed |
| [7. Results](docs/RESULTS.md) | The whole story in one page | What the numbers do not show, and what I would do next |

## How it fits together

```
Daily data (Stages 1 to 4)

  Yahoo Finance --> append-only Parquet store --> DuckDB views: the data as known at any date
    --> 39 causal features and labels --> walk-forward models, every run tracked in MLflow
    --> event-driven backtester: next-open fills, every cost --> Sharpe, deflated for every try

Order books and live trading (Stages 5 and 6)

  exchange feed (WebSocket) --> recorder --> 26 order-book features --> LightGBM, 5 s ahead
  exchange feed --> live trader: the same feature engine and model --> orders over binary TCP
    --> event log --> audit: features against a replay, live against paper, fills against the ledger
```

Every stage is built to make one kind of self-deception impossible rather than unlikely: data
revised after the fact, features that peek, fills at prices already seen, validation that leaks,
and a live system that quietly differs from its research. [ARCHITECTURE.md](docs/ARCHITECTURE.md)
has the full data flow and the reason for each design decision.

## Quick start

Python 3.10 or later:

```bash
git clone https://github.com/ramp02/quant-research-platform
cd quant-research-platform
pip install -e ".[dev,ml]"            # ml: LightGBM, PyTorch (the CPU build is enough), MLflow
pytest                                # 213 tests

quantlab --data demo fetch AAA BBB CCC SPY --source synthetic   # generated prices, no network
quantlab --data demo backtest equal --every 21                  # equal weights, monthly, every cost
quantlab fetch                        # or real data: 24 large caps and SPY since 2000, from Yahoo
```

Every command, and the Python API, are in [USAGE.md](docs/USAGE.md).

### The live demo: 5 minutes on your machine

The exchange needs Java 21 or later. From an empty folder:

```bash
git clone https://github.com/ramp02/low-latency-exchange
git clone https://github.com/ramp02/quant-research-platform
cd low-latency-exchange && ./mvnw package -DskipTests && cd ..    # mvnw.cmd on Windows
cd quant-research-platform && pip install -e ".[live]"            # the core and LightGBM only
quantlab live demo --exchange ../low-latency-exchange --minutes 5
```

The demo starts the exchange on a fresh journal, then its 12 trading bots, then the trader with
the model in [`models/lightgbm-5s`](models/lightgbm-5s), and opens the trader's dashboard in your
browser. At the end it writes the run's report, with Stage 6's three checks, stops every process
it started and deletes the exchange's journal. While it runs, the exchange listens on ports 9000
and 8080 for programs on the same computer only: other machines cannot connect to it.

## Testing

213 tests run on every push, on Python 3.10 with pandas 2 and on Python 3.12 with pandas 3. Most
are written to catch the future leaking in: truncation audits that cut the data short and demand
bit-identical results, random walks on which nothing may score, and a live run checked against a
replay of its own market data. [`scripts/mutation_check.py`](scripts/mutation_check.py) plants 31
bugs of the kind that make backtests lie, one at a time, and the tests catch every one.
[TESTING.md](docs/TESTING.md) lists what each group of tests checks.

## Built with

Python, pandas, NumPy, PyArrow (Parquet), DuckDB, LightGBM, PyTorch, MLflow, websockets,
matplotlib (the charts), pytest, Hypothesis and GitHub Actions. The exchange it trades against is
Java 21 and Netty, in [its own repository](https://github.com/ramp02/low-latency-exchange).

## Documentation

- [Results](docs/RESULTS.md): the whole story in one page, what it does not show, and what I would
  do next
- [One page per stage](docs/stages/1-data.md): what was built, how it is proved, and what it found
- [Usage](docs/USAGE.md): every command, and the Python API
- [Architecture](docs/ARCHITECTURE.md): the data flow, and why each design decision was made
- [Testing](docs/TESTING.md): what the tests check

## Licence

[MIT](LICENSE)
