[quantlab](../README.md)

# Usage

```bash
pip install -e ".[dev,ml]"              # ml: LightGBM, PyTorch (the CPU build is enough) and MLflow
pip install -e ".[live]"                # or only what live run and live demo need: LightGBM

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

quantlab live train --model lightgbm --horizon 5            # walk-forward first, calibrated to bps, then a final fit
quantlab live paper 20261203-232448-lightgbm-5s             # the strategy on its own recording, filled at the quote
quantlab live run 20261203-232448-lightgbm-5s --minutes 40  # trade the exchange (dashboard: a file, every 5 s)
quantlab live report --ledger exchange/ledger.db --out docs # replay, paper on the same frames, the exchange's ledger
quantlab live demo --exchange ../low-latency-exchange       # the exchange, its bots and a 5-minute run, then the report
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
