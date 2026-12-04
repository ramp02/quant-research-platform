[quantlab](../../README.md) · Previous: [Stage 2, features and labels](2-features.md) · Next: [Stage 4, models](4-models.md)

# Stage 3: a backtester that charges for everything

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
| Mutation check | 7 planted bugs (filling at the decision price, impact from same-day volume, orders or targets not following a split, shorts not paying dividends, the wrong slippage sign on sales, borrow charged on longs): **all caught** by the tests ([`scripts/mutation_check.py`](../../scripts/mutation_check.py)) |
| Cash audit | Ten years with splits, dividends, shorts, costs and capped fills: final cash equals capital − fills − commission + dividends − borrow + cash in lieu, to 1e-9 |
| Statistics | PSR is calibrated on skewed returns (above 0.95 in 5.3% of samples whose true Sharpe ratio is the threshold; assuming normality, 9.6%). The expected best Sharpe ratio of 10, 100 and 1,000 trials is within 2.4%, 1.0% and 0.4% of simulation |

**Results on 26 years of real data** (24 large caps and SPY, from January 2001, $1 million)

![Growth of $1 after every cost](../backtests.png)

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

![80 strategies against the best Sharpe ratio luck alone would give](../sweep.png)

- The best, long-only momentum, has a Sharpe ratio of 0.88 and a probabilistic Sharpe ratio of
  1.00: on its own, it looks certain. But the 80 Sharpe ratios spread so widely that the best of
  80 strategies with no skill at all would be expected to reach 1.16, and its **deflated Sharpe
  ratio is 0.08**
- That test is conservative here, because long-only books share the market's return and widen the
  spread. The long-short half tells the same story without that: its best (0.57, long the stocks
  with the most idiosyncratic volatility) is below the 0.73 that luck gives among 40, and it is
  Stage 2's survivorship bias again
- Costs take 0.16 of Sharpe ratio on average from weekly strategies and 0.07 from monthly ones

---

[quantlab](../../README.md) · Previous: [Stage 2, features and labels](2-features.md) · Next: [Stage 4, models](4-models.md)
