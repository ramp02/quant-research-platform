"""Stage 3: the backtester's timing, fills, costs and books, checked against hand-worked examples,
an independent returns recursion, and strategies that must, or must not, make money."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quantlab import cli
from quantlab.backtest import (Backtest, BuyAndHold, CostModel, DataFeed, RankStrategy, Result, Signals,
                               Strategy, deflated_sharpe, expected_max_sharpe, probabilistic_sharpe,
                               sharpe_ratio, sweep)
from quantlab.backtest.events import CLOSE, OPEN, EventQueue, Fill, OrderSubmitted, SessionClose, SessionOpen
from quantlab.backtest.metrics import (cagr, drawdowns, longest_drawdown, returns_before_costs, skew_kurtosis,
                                       summarize)

from conftest import closes_panel, gbm_panel, panel_frame

FREE = CostModel.free()
#: no costs, no volume cap, fractional shares, every change traded: the books must match pure arithmetic
EXACT = dict(costs=FREE, participation=None, fractional=True, min_trade=0.0, max_gross=None, benchmark=None)


class Script(Strategy):
    """Plays back fixed decisions, keyed by sessions since the start."""

    def __init__(self, plan: dict):
        self.plan = plan

    def decide(self, ctx):
        return self.plan.get(ctx.step)


def wide(panel: pd.DataFrame, field: str) -> pd.DataFrame:
    return panel.set_index(["date", "symbol"])[field].unstack("symbol")


def long(frame: pd.DataFrame) -> pd.Series:
    """Dates by symbols to a series indexed by (date, symbol)."""
    return frame.unstack().swaplevel().sort_index()


# ------------------------------------------------------------------ events, costs, data


def test_events_run_in_time_then_priority_then_arrival_order():
    queue = EventQueue()
    day = pd.Timestamp("2024-01-02")

    def fill(order_id):
        return Fill(time=day + OPEN, order_id=order_id, symbol="X", quantity=1.0, price=1.0, reference=1.0,
                    commission=0.0, spread_cost=0.0, impact_cost=0.0)

    for event in [OrderSubmitted(time=day + CLOSE, order=None), SessionClose(time=day + CLOSE, session=1),
                  fill(1), fill(2), SessionOpen(time=day + OPEN, session=1),
                  SessionClose(time=day - pd.Timedelta(days=1) + CLOSE, session=0)]:
        queue.push(event)
    popped = [queue.pop() for _ in range(len(queue))]
    assert [type(e).__name__ for e in popped] == ["SessionClose", "SessionOpen", "Fill", "Fill", "SessionClose",
                                                  "OrderSubmitted"]
    assert [e.order_id for e in popped if isinstance(e, Fill)] == [1, 2]


def test_cost_model_by_hand():
    costs = CostModel()
    assert costs.commission(100, 10_000) == 1.0                  # $0.50 at 0.5c a share, raised to the $1 minimum
    assert costs.commission(-10_000, -1_000_000) == 50.0         # 0.5c a share, either side
    assert costs.commission(1_000, 50) == pytest.approx(0.5)     # a 5c stock: capped at 1% of the value
    assert costs.commission(0, 0) == 0.0
    spread, impact = costs.slippage(1_000_000, 0.02, 100_000_000)
    assert spread == pytest.approx(0.0005) and impact == pytest.approx(0.02 * math.sqrt(0.01))
    assert costs.slippage(4_000_000, 0.02, 1e8)[1] == pytest.approx(2 * impact)    # 4x the size, 2x the impact
    assert costs.slippage(0, 0.02, 1e8) == (0.0005, 0.0)
    assert math.isnan(costs.slippage(1e6, 0.02, np.nan)[1])                         # no volume history
    assert CostModel(impact=0).slippage(1e6, np.nan, np.nan) == (0.0005, 0.0)
    assert costs.borrow_rate() == pytest.approx(0.005 / 252)
    assert FREE.commission(100, 10_000) == 0 and FREE.slippage(1e6, 0.02, 1e8) == (0.0, 0.0)


def test_feed_knows_volume_and_volatility_only_from_earlier_bars():
    panel = gbm_panel(2, 60, seed=1)
    halted = (panel["symbol"] == "S01") & (panel["date"] == panel["date"].unique()[30])
    feed = DataFeed(panel[~halted], window=21)
    assert feed.symbols == ["S00", "S01", "SPY"] and len(feed) == 60
    assert not feed.traded[30, 1] and np.isnan(feed.close[30, 1])
    assert feed.last_close[30, 1] == feed.close[29, 1]
    assert feed.split[30, 1] == 1 and feed.dividend[30, 1] == 0

    closes, dollars = wide(panel, "close")["S00"].to_numpy(), (wide(panel, "close") * wide(panel, "volume"))
    returns = closes[1:] / closes[:-1] - 1                      # returns[k] is bar k + 1's
    assert feed.sigma[40, 0] == pytest.approx(np.std(returns[18:39], ddof=1), rel=1e-12)   # bars 19 to 39
    assert feed.adv[40, 0] == pytest.approx(dollars["S00"].iloc[19:40].mean(), rel=1e-12)
    assert np.isnan(feed.sigma[21, 0]) and np.isfinite(feed.sigma[22, 0]) and np.isfinite(feed.adv[21, 0])
    # a halted stock's window counts its own bars: at session 31 they are sessions 9 to 29
    assert feed.adv[31, 1] == pytest.approx(dollars["S01"].iloc[9:30].mean(), rel=1e-12)

    with pytest.raises(ValueError):
        feed.close[0, 0] = 1.0                                  # no component can change the market
    history = feed.history("close", 10, 3)
    assert list(history.index) == list(feed.sessions[8:11])
    np.testing.assert_array_equal(history.to_numpy(), feed.close[8:11])
    with pytest.raises(ValueError):
        feed.history("split", 10, 3)


def test_signals_pivot_onto_the_feed(synthetic_panel, synthetic_features):
    feed = DataFeed(synthetic_panel)
    signals = Signals(synthetic_features, feed)
    grid = signals.grid("ret_5")
    assert grid.shape == (len(feed), len(feed.symbols)) and not grid.flags.writeable
    row = 500
    expected = synthetic_features.xs(feed.sessions[row], level="date")["ret_5"]
    for symbol, value in expected.items():
        assert grid[row, feed.column[symbol]] == value or (np.isnan(value) and np.isnan(grid[row, feed.column[symbol]]))
    assert np.isnan(grid[:, feed.column["SPY"]]).all()          # the benchmark is not in the feature universe
    flat = Signals(synthetic_features.reset_index(), feed)        # (date, symbol) columns work too
    np.testing.assert_array_equal(flat.grid("ret_5"), grid)
    with pytest.raises(KeyError, match="no signal named"):
        signals.grid("nope")


# ------------------------------------------------------------------ the books


class RandomBook(Strategy):
    """New random long-short weights at every close, gross between 0.2 and 1.5."""

    def __init__(self, seed: int):
        self.seed = seed

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.log: dict[int, pd.Series] = {}

    def decide(self, ctx):
        names = list(ctx.prices().index)
        w = self.rng.normal(size=len(names))
        w *= self.rng.uniform(0.2, 1.5) / np.abs(w).sum()
        self.log[ctx.session] = pd.Series(w, index=names)
        return dict(zip(names, w))


def test_engine_matches_an_independent_returns_recursion():
    """With weights w chosen at close d and the book's weights u at that close, the next session's
    return is sum(u * overnight) + sum(w * (1 + overnight) * intraday): the old book rides the gap,
    the new one is bought at the open. Computed here from prices alone, with no engine code."""
    panel = gbm_panel(6, 300, seed=11)
    strategy = RandomBook(seed=3)
    result = Backtest(panel, strategy, **EXACT).run()

    opens, closes = wide(panel, "open"), wide(panel, "close")
    equity = [1_000_000.0]
    held = pd.Series(0.0, index=closes.columns)
    for d in range(len(closes) - 1):
        w = strategy.log[d].reindex(closes.columns, fill_value=0.0)
        overnight = opens.iloc[d + 1] / closes.iloc[d] - 1
        intraday = closes.iloc[d + 1] / opens.iloc[d + 1] - 1
        growth = 1 + (held * overnight).sum() + (w * (1 + overnight) * intraday).sum()
        equity.append(equity[-1] * growth)
        held = w * (closes.iloc[d + 1] / closes.iloc[d]) / growth
    np.testing.assert_allclose(result.equity.to_numpy(), equity, rtol=1e-10)
    assert (result.daily["equity"] - result.daily[["cash", "long", "short"]].sum(axis=1)).abs().max() < 1e-6


def test_buy_and_hold_through_a_split_and_a_dividend_by_hand():
    panel = panel_frame([
        (100, 101, 99, 100, 1e6, 1.0, 0.0),        # Mon: decide to buy $10,000 at the close of 100
        (100, 103, 99, 102, 1e6, 1.0, 0.0),        # Tue: 100 shares bought at the open
        (51, 52, 49, 50, 2e6, 2.0, 0.0),           # Wed: 2-for-1 split, 200 shares
        (50, 50, 49, 49.5, 2e6, 1.0, 0.5),         # Thu: 50c dividend on 200 shares
        (49.5, 51, 49, 50, 2e6, 1.0, 0.0),         # Fri
    ])
    result = Backtest(panel, BuyAndHold("X", reinvest=None), capital=10_000, **{**EXACT, "fractional": False}).run()
    assert result.equity.tolist() == [10_000, 10_200, 10_000, 10_000, 10_100]
    assert result.daily["cash"].tolist() == [10_000, 0, 0, 100, 100]
    assert result.daily["dividends"].tolist() == [0, 0, 0, 100, 0]
    assert result.trades[["quantity", "price"]].values.tolist() == [[100, 100]]
    assert len(result.orders) == 1                # the split moved the target too: nothing left to buy


def test_a_split_that_leaves_a_fraction_pays_cash_in_lieu():
    panel = panel_frame([(100, 100, 100, 100, 1e6, 1.0, 0.0), (100, 100, 100, 100, 1e6, 1.0, 0.0),
                         (66, 68, 66, 67, 1e6, 1.5, 0.0)])
    whole = Backtest(panel, BuyAndHold("X", reinvest=None), capital=10_150, **{**EXACT, "fractional": False}).run()
    # 101 shares become 151.5: 151 kept, half a share paid out at the open of 66
    assert whole.daily["cash_in_lieu"].tolist() == [0, 0, 33]
    assert whole.daily["cash"].iloc[-1] == 50 + 33 and whole.equity.iloc[-1] == 83 + 151 * 67
    assert len(whole.orders) == 1
    fractional = Backtest(panel, BuyAndHold("X", reinvest=None), capital=10_150, **EXACT).run()
    assert fractional.daily["cash"].iloc[-1] == 0 and fractional.equity.iloc[-1] == pytest.approx(152.25 * 67)


def test_shorts_pay_borrow_and_dividends():
    rows = [(100, 100, 100, 100, 1e6, 1.0, 0.0)] * 4
    rows[3] = (100, 100, 100, 100, 1e6, 1.0, 1.0)              # $1 dividend goes ex on day 3
    costs = CostModel(0, 0, 0, 0, 0, borrow_bps=252)          # 0.01% of short value a session
    result = Backtest(panel_frame(rows), Script({0: {"X": -0.5}}), capital=10_000,
                      **{**EXACT, "costs": costs}).run()
    assert result.trades["quantity"].tolist() == [-50]
    assert result.daily["short"].tolist() == [0, -5000, -5000, -5000]
    assert result.daily["borrow"].tolist() == pytest.approx([0, 0.5, 0.5, 0.5])
    assert result.daily["dividends"].tolist() == [0, 0, 0, -50]
    assert result.equity.tolist() == pytest.approx([10_000, 9999.5, 9999, 9948.5])


def test_accounting_identities_on_a_long_run(synthetic_panel, synthetic_features):
    """Splits, dividends, costs, volume caps and whole shares over ten years: every dollar of cash is
    explained by the fills, dividends, borrow fees and cash in lieu, and equity is cash plus positions."""
    result = Backtest(synthetic_panel, RankStrategy("ret_21", top=2, bottom=1, every=7, low=True),
                      signals=synthetic_features, capital=50_000_000).run()
    daily, trades = result.daily, result.trades
    assert len(trades) > 500 and daily["dividends"].abs().sum() > 0 and (result.orders["status"] == "partial").any()
    cash = (50_000_000 - (trades["quantity"] * trades["price"] + trades["commission"]).sum() + daily["dividends"].sum()
            - daily["borrow"].sum() + daily["cash_in_lieu"].sum())
    assert daily["cash"].iloc[-1] == pytest.approx(cash, rel=1e-9)
    np.testing.assert_allclose(daily["equity"], daily[["cash", "long", "short"]].sum(axis=1), rtol=1e-12)
    assert daily["commission"].sum() == pytest.approx(trades["commission"].sum())
    assert daily["spread"].sum() == pytest.approx(trades["spread_cost"].sum())
    assert daily["impact"].sum() == pytest.approx(trades["impact_cost"].sum())


# ------------------------------------------------------------------ fills


def test_fills_pay_the_spread_and_square_root_impact_by_hand():
    panel = gbm_panel(1, 60, seed=2)
    feed = DataFeed(panel)
    start = feed.sessions[30]
    plan = {0: {"S00": 0.5}, 2: {}}
    result = Backtest(feed, Script(plan), start=start, participation=None, benchmark=None).run()
    buy, sell = result.trades.iloc[0], result.trades.iloc[1]
    j = feed.column["S00"]

    q = math.trunc(0.5 * 1_000_000 / feed.close[30, j])
    ref = feed.open[31, j]
    impact = feed.sigma[31, j] * math.sqrt(q * ref / feed.adv[31, j])
    assert buy["time"] == feed.sessions[31] + OPEN and buy["quantity"] == q
    assert buy["price"] == pytest.approx(ref * (1 + 0.0005 + impact), rel=1e-12)
    assert buy["commission"] == pytest.approx(max(0.005 * q, 1.0))
    assert buy["spread_cost"] == pytest.approx(q * ref * 0.0005) and buy["impact_cost"] == pytest.approx(q * ref * impact)
    assert result.daily["cash"].iloc[1] == pytest.approx(1_000_000 - q * buy["price"] - buy["commission"])

    ref = feed.open[33, j]                                     # the exit, two sessions later, gets a lower price
    impact = feed.sigma[33, j] * math.sqrt(q * ref / feed.adv[33, j])
    assert sell["quantity"] == -q and sell["price"] == pytest.approx(ref * (1 - 0.0005 - impact), rel=1e-12)

    # given back their costs, the returns are exactly those of the same trades made for free
    free = Backtest(feed, Script(plan), start=start, **{**EXACT, "fractional": False}).run()
    assert result.returns_before_costs.iloc[0] == pytest.approx(free.returns.iloc[0], abs=1e-12)
    assert result.returns.iloc[0] < free.returns.iloc[0]


def test_impact_uses_only_volume_known_before_the_open():
    panel = gbm_panel(1, 60, seed=4)
    dates = panel["date"].unique()

    def fill_price(volume_day=None):
        changed = panel.copy()
        if volume_day is not None:
            rows = (changed["symbol"] == "S00") & (changed["date"] == dates[volume_day])
            changed.loc[rows, "volume"] *= 100
        result = Backtest(changed, Script({0: {"S00": 0.9}}), start=dates[30], participation=None,
                          benchmark=None).run()
        return result.trades["price"].iloc[0]

    baseline = fill_price()
    assert fill_price(31) == baseline                          # the session's own volume is unknown at its open
    assert fill_price(32) == baseline
    assert fill_price(30) < baseline                           # yesterday's volume is known: more liquidity, less impact


def test_volume_cap_spreads_a_large_order_over_several_sessions():
    panel = closes_panel([10.0] * 30, volume=10_000)            # $100,000 a day: at most $5,000 (500 shares) a fill
    dates = panel["date"]
    result = Backtest(panel, BuyAndHold("X", reinvest=None), capital=12_000, start=dates[22], costs=FREE,
                      benchmark=None).run()
    assert result.trades["quantity"].tolist() == [500, 500, 200]
    assert list(result.trades["time"]) == [d + OPEN for d in dates[23:26]]
    assert result.orders["status"].tolist() == ["partial", "partial", "filled"]
    assert result.daily["cash"].iloc[-1] == 0
    uncapped = Backtest(panel, BuyAndHold("X", reinvest=None), capital=12_000, start=dates[22], costs=FREE,
                        participation=None, benchmark=None).run()
    assert uncapped.trades["quantity"].tolist() == [1200]


def test_a_halt_cancels_the_order_and_the_engine_tries_again():
    x = closes_panel([10.0, 11.0, 12.0, 13.0, 14.0], "X")
    y = closes_panel([20.0] * 5, "Y")
    panel = pd.concat([x.drop(index=1), y], ignore_index=True)  # X does not trade on day 1
    result = Backtest(panel, Script({0: {"X": 0.5}}), capital=10_000, **EXACT).run()
    assert result.orders["status"].tolist() == ["cancelled", "filled"]
    assert result.orders["note"].iloc[0] == "no bar"
    assert result.trades["time"].tolist() == [y["date"].iloc[2] + OPEN]
    assert result.trades["quantity"].iloc[0] == pytest.approx(500)   # sized at day 0's close, still the target


def test_a_split_while_an_order_waits_rescales_it():
    panel = panel_frame([(100, 100, 100, 100, 1e6, 1.0, 0.0), (50, 50, 50, 50, 2e6, 2.0, 0.0),
                         (50, 50, 50, 50, 2e6, 1.0, 0.0)])
    result = Backtest(panel, Script({0: {"X": 0.5}}), capital=10_000, delay=1, **{**EXACT, "fractional": False}).run()
    assert result.trades[["quantity", "price"]].values.tolist() == [[100, 50]]     # 50 shares decided, 100 filled
    assert len(result.orders) == 1 and result.equity.tolist() == [10_000, 10_000, 10_000]


def test_delay_moves_every_fill_later():
    panel = gbm_panel(2, 40, seed=6)
    feed = DataFeed(panel)
    for delay in (0, 1, 3):
        result = Backtest(feed, Script({0: {"S00": 0.5}}), start=feed.sessions[10], delay=delay, **EXACT).run()
        assert result.trades["time"].tolist() == [feed.sessions[11 + delay] + OPEN]


def test_risk_limit_small_changes_and_exits():
    x = closes_panel([10.0, 10, 10, 1, 1, 1, 1], "X")
    y = closes_panel([20.0] * 7, "Y")
    plan = {0: {"X": 0.1, "Y": 1.9},          # gross 2: scaled down to 0.05 and 0.95
            2: {"X": 0.05, "Y": 0.955},        # a 0.5% change: below the 1% minimum, skipped
            3: {"Y": 0.95}}                    # X has fallen 90%, to 0.5% of equity: its exit still goes through
    result = Backtest(pd.concat([x, y], ignore_index=True), Script(plan), capital=10_000, costs=FREE,
                      participation=None, fractional=True, min_trade=0.01, max_gross=1.0, benchmark=None).run()
    trades, days = result.trades, x["date"]
    assert trades.loc[trades["time"] == days[1] + OPEN, "quantity"].tolist() == pytest.approx([50, 475])
    assert (trades["time"] == days[3] + OPEN).sum() == 0
    exits = trades[(trades["symbol"] == "X") & (trades["quantity"] < 0)]
    assert exits["quantity"].tolist() == pytest.approx([-50]) and exits["time"].tolist() == [days[4] + OPEN]


# ------------------------------------------------------------------ no peeking


class Peeker(Strategy):
    def reset(self):
        self.seen = []

    def decide(self, ctx):
        self.seen.append((ctx.session, ctx.date, ctx.history("close", 10_000), ctx.prices(), ctx.signal("ret_5")))
        return None


def test_the_context_never_shows_a_strategy_anything_after_today(synthetic_panel, synthetic_features):
    peeker = Peeker()
    Backtest(synthetic_panel, peeker, signals=synthetic_features, start="2004-01-01", end="2004-03-01").run()
    closes = wide(synthetic_panel, "close")
    assert len(peeker.seen) > 30
    for session, date, history, prices, signal in peeker.seen:
        assert history.index[-1] == date and len(history) == session + 1
        pd.testing.assert_series_equal(prices, closes.loc[date].dropna(), check_names=False, check_index_type=False)
        today = synthetic_features.xs(date, level="date")["ret_5"].dropna()
        pd.testing.assert_series_equal(signal.sort_index(), today.sort_index(), check_names=False,
                                       check_index_type=False)


@pytest.fixture(scope="module")
def walk() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random walks, and signals that know the future to different degrees."""
    panel = gbm_panel(12, 800, seed=21)
    opens, closes = wide(panel, "open"), wide(panel, "close")
    signals = pd.DataFrame({
        "future": long(opens.shift(-2) / opens.shift(-1) - 1),     # exactly what a position bought tomorrow earns
        "intraday": long(closes.shift(-1) / opens.shift(-1) - 1),   # tomorrow's open to close
        "gap": long(opens.shift(-1) / closes - 1),                  # tonight's gap: over before any order fills
        "honest": long(closes / closes.shift(5) - 1),               # a 5-day return, known at the close
    })
    signals.index.names = ["date", "symbol"]
    return panel, signals


@pytest.mark.parametrize("signal, delay, low, high", [
    ("future", 0, 10, math.inf),        # knowing the return you will earn is spectacular...
    ("future", 1, -2, 2),               # ...unless the order is a day late
    ("intraday", 0, 5, math.inf),       # the fill is at the open, so the open-to-close move is captured
    ("gap", 0, -2, 2),                  # but not the overnight gap before it: no fill at the decision price
    ("honest", 0, -2, 2),               # and nothing observable predicts a random walk
])
def test_only_foresight_of_what_comes_after_the_fill_pays(walk, signal, delay, low, high):
    panel, signals = walk
    result = Backtest(panel, RankStrategy(signal, top=3, bottom=3, every=1), signals=signals, delay=delay,
                      **EXACT).run()
    assert low < result.metrics()["sharpe"] < high


# ------------------------------------------------------------------ statistics


def test_metrics_by_hand():
    r = np.array([0.01, -0.01, 0.02, 0.0])
    assert sharpe_ratio(r) == pytest.approx(0.005 / np.std(r, ddof=1))
    assert sharpe_ratio(r, 252) == pytest.approx(0.005 / np.std(r, ddof=1) * math.sqrt(252))
    assert math.isnan(sharpe_ratio([0.01, 0.01]))
    equity = pd.Series([100.0, 120, 90, 130, 117], index=pd.date_range("2020-01-01", periods=5))
    np.testing.assert_allclose(drawdowns(equity), [0, 0, -0.25, 0, -0.1])
    assert longest_drawdown(equity) == 2
    two_years = pd.Series([100.0, 121.0], index=pd.to_datetime(["2000-01-01", "2002-01-01"]))
    assert cagr(two_years) == pytest.approx(1.21 ** (365.25 / 731) - 1)
    skew, kurt = skew_kurtosis(np.random.default_rng(0).standard_normal(200_000))
    assert abs(skew) < 0.02 and kurt == pytest.approx(3, abs=0.05)


def test_summary_separates_costs_from_returns():
    dates = pd.to_datetime(["2020-01-01", "2020-07-01", "2021-01-01"])
    daily = pd.DataFrame({"equity": [100.0, 99.0, 101.0], "traded": [0.0, 100.0, 50.0], "commission": [0, 1.5, 0],
                          "spread": [0, 0.5, 0], "impact": [0.0, 0, 0], "borrow": [0.0, 0, 0]}, index=dates)
    np.testing.assert_allclose(returns_before_costs(daily), [0.01, 2 / 99])
    stats = summarize(daily)
    assert stats["total_return"] == pytest.approx(0.01)
    assert stats["turnover"] == pytest.approx(150 / 2 / 100 / (366 / 365.25))
    assert stats["costs_per_year"] == pytest.approx(2 / 100 / (366 / 365.25))
    assert stats["max_drawdown"] == pytest.approx(-0.01)


def test_probabilistic_sharpe_is_calibrated_for_skewed_fat_tailed_returns():
    """When the true Sharpe ratio equals the threshold, PSR should exceed 0.95 only 5% of the time.
    These returns have skew -1.4 and kurtosis 6; assuming normality would say so 10% of the time."""
    rng = np.random.default_rng(7)
    true_sharpe, hits, runs = 0.3, 0, 4000
    for _ in range(runs):
        x = -(rng.gamma(2.0, 1.0, 500) - 2.0) / math.sqrt(2.0)     # mean 0, sd 1, skew -1.41
        hits += probabilistic_sharpe(x + true_sharpe, threshold=true_sharpe) > 0.95
    assert hits / runs == pytest.approx(0.05, abs=0.015)


@pytest.mark.parametrize("trials, tolerance", [(10, 0.04), (100, 0.02), (1000, 0.01)])
def test_expected_max_sharpe_matches_simulation(trials, tolerance):
    rng = np.random.default_rng(trials)
    sd = 0.04
    simulated = (rng.standard_normal((4000, trials)) * sd).max(axis=1).mean()
    assert expected_max_sharpe(trials, sd ** 2) == pytest.approx(simulated, rel=tolerance)
    assert expected_max_sharpe(1, sd ** 2) == 0


def test_deflation_catches_the_best_of_many_worthless_strategies():
    rng = np.random.default_rng(3)
    r = rng.normal(0.001, 0.01, 1000)
    assert deflated_sharpe(r, [sharpe_ratio(r)]) == pytest.approx(probabilistic_sharpe(r))   # one trial
    assert deflated_sharpe(r, [0.1, 0.1, 0.1]) == pytest.approx(probabilistic_sharpe(r))     # no spread
    trials = rng.normal(0, 0.01, (50, 1000))
    sharpes = [sharpe_ratio(t) for t in trials]
    best = trials[int(np.argmax(sharpes))]
    assert probabilistic_sharpe(best) > 0.95 > deflated_sharpe(best, sharpes)


def test_sweep_ranks_and_deflates_every_trial(walk):
    panel, signals = walk
    strategies = [RankStrategy(name, top=3, bottom=bottom, every=every)
                  for name in ("honest", "gap") for bottom in (0, 3) for every in (1, 5)]
    table = sweep(panel, strategies, signals=signals, costs=FREE, benchmark=None)
    assert len(table) == 8 and (table["trials"] == 8).all()
    assert list(table.index) == [s.name for s in strategies]
    assert (table["deflated_sharpe"] < table["probabilistic_sharpe"]).all()
    assert table["deflated_sharpe"].max() < 0.95                 # nothing survives: these signals are noise


# ------------------------------------------------------------------ runs as a whole


def test_runs_are_deterministic_and_round_trip(tmp_path, synthetic_panel, synthetic_features):
    strategy = RankStrategy("mom_12_1_csr", top=2, bottom=1, every=10)
    first = Backtest(synthetic_panel, strategy, signals=synthetic_features).run()
    again = Backtest(synthetic_panel, strategy, signals=synthetic_features).run()
    pd.testing.assert_frame_equal(first.daily, again.daily, check_exact=True)
    pd.testing.assert_frame_equal(first.trades, again.trades, check_exact=True)
    loaded = Result.load(first.save(tmp_path / "run"))
    pd.testing.assert_frame_equal(loaded.daily, first.daily, check_exact=True, check_freq=False)
    pd.testing.assert_frame_equal(loaded.trades, first.trades, check_exact=True)
    pd.testing.assert_frame_equal(loaded.orders, first.orders, check_exact=True)
    pd.testing.assert_series_equal(loaded.benchmark, first.benchmark, check_exact=True, check_freq=False)
    assert loaded.info == first.info and pd.Series(loaded.metrics()).equals(pd.Series(first.metrics()))


def test_bad_input_fails_loudly(synthetic_panel, synthetic_features):
    feed = DataFeed(synthetic_panel)
    with pytest.raises(KeyError, match="not in the data"):
        Backtest(feed, Script({0: {"NOPE": 1.0}})).run()
    with pytest.raises(ValueError, match="no signals"):
        Backtest(feed, RankStrategy("ret_5")).run()
    with pytest.raises(KeyError, match="no signal named"):
        Backtest(feed, RankStrategy("nope"), signals=synthetic_features).run()
    other = Signals(synthetic_features, DataFeed(synthetic_panel[synthetic_panel["symbol"] != "AAA"]))
    with pytest.raises(ValueError, match="different feed"):
        Backtest(feed, RankStrategy("ret_5"), signals=other)
    with pytest.raises(ValueError, match="no sessions"):
        Backtest(feed, BuyAndHold(), start="2030-01-01")
    with pytest.raises(ValueError):
        RankStrategy("ret_5", top=0)


def test_backtest_commands(tmp_path, capsys):
    data = str(tmp_path / "store")
    assert cli.main(["--data", data, "fetch", "AAA", "BBB", "CCC", "DDD", "EEE", "SPY", "--source", "synthetic",
                     "--start", "2003-01-01", "--end", "2006-12-31"]) == 0
    assert cli.main(["--data", data, "backtest", "hold"]) == 0
    assert cli.main(["--data", data, "backtest", "equal", "--every", "10", "--costs", "free"]) == 0
    saved = tmp_path / "rank"
    assert cli.main(["--data", data, "backtest", "rank", "ret_21", "--top", "2", "--bottom", "2", "--low",
                     "--save", str(saved)]) == 0
    table = tmp_path / "sweep.csv"
    assert cli.main(["--data", data, "backtest", "sweep", "--signals", "ret_5,vol_63", "--every", "5", "--top", "2",
                     "--csv", str(table)]) == 0
    assert cli.main(["--data", data, "backtest", "rank", "nonsense"]) == 1
    assert cli.main(["--data", data, "backtest", "hold", "ZZZ"]) == 1
    assert cli.main(["--data", data, "backtest", "equal", "--benchmark", "QQQ"]) == 1
    out = capsys.readouterr().out
    assert "BuyAndHold symbols=SPY" in out and "EqualWeight every=10" in out and "deflated Sharpe" in out
    assert Result.load(saved).info["params"] == {"signal": "ret_21", "top": 2, "bottom": 2, "every": 21, "low": True}
    assert len(pd.read_csv(table)) == 8
