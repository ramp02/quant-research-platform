[quantlab](../../README.md) · Previous: [Stage 1, the data layer](1-data.md) · Next: [Stage 3, the backtester](3-backtester.md)

# Stage 2: features and labels that cannot see the future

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

![Information coefficient of each feature, 5-day and 21-day labels](../feature_ic.png)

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

---

[quantlab](../../README.md) · Previous: [Stage 1, the data layer](1-data.md) · Next: [Stage 3, the backtester](3-backtester.md)
