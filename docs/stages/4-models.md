[quantlab](../../README.md) · Previous: [Stage 3, the backtester](3-backtester.md) · Next: [Stage 5, order books](5-order-books.md)

# Stage 4: models that are only ever scored on the future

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

![The same model under four validation schemes](../validation.png)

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

![Every model against momentum and the baselines](../models.png)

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

The study is one script, [`scripts/model_study.py`](../../scripts/model_study.py), which can also log
all 14 books to MLflow. `quantlab model train` does the same for one model, and
`quantlab model runs` lists every run with the Sharpe ratio luck alone would give.

---

[quantlab](../../README.md) · Previous: [Stage 3, the backtester](3-backtester.md) · Next: [Stage 5, order books](5-order-books.md)
