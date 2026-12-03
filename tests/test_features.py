"""Stage 2 features. The library is causal by construction (per-bar inputs, fixed windows). These
tests check that three independent ways: the truncation audit, the lookback audit, and the live
engine matching the batch values bit for bit. Canary features with classic leaks prove the audits
would notice a mistake."""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
import pytest

from quantlab.data.catalog import Catalog
from quantlab.data.schema import DIVIDEND, SPLIT
from quantlab.features import (CrossSectional, Feature, FeatureSet, OnlineFeatureEngine, default_features,
                               load_panel, lookback_audit, prepare, truncation_audit)
from quantlab.features import library as lib
from quantlab.features.inputs import Market, align_market
from quantlab.features.windows import lag, rolling_max, rolling_std, rolling_sum, windows
from quantlab.labels import LabelSpec, make_labels

from conftest import actions_frame, bars_frame, closes_panel, panel_frame, symbol_data, ts


def same(a, b) -> bool:
    """Equal bit for bit, NaN matching NaN."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(((a == b) | (np.isnan(a) & np.isnan(b))).all())


def dates_of(panel: pd.DataFrame) -> np.ndarray:
    return np.sort(panel["date"].unique())


# ------------------------------------------------------------------ windows


def test_windows_read_exactly_the_last_w_values():
    x = np.arange(1.0, 8.0)
    w = windows(x, 3)
    assert np.isnan(w[1, 0]) and w[1, 1:].tolist() == [1, 2]
    assert w[6].tolist() == [5, 6, 7]
    assert lag(x, 2)[2:].tolist() == x[:-2].tolist() and np.isnan(lag(x, 2)[:2]).all()
    assert np.isnan(lag(x, 10)).all()


def test_rolling_values_do_not_depend_on_how_much_history_came_before(rng):
    x = rng.standard_normal(500)
    for f in (partial(rolling_sum, w=21), partial(rolling_std, w=21), partial(rolling_max, w=21)):
        assert same(f(x)[100:], f(x[80:])[20:])


# ------------------------------------------------------------------ the audits


def test_default_features_pass_the_truncation_audit(synthetic_panel):
    cuts = ["2002-03-14", "2004-07-01", "2006-11-30", "2009-06-15"]
    report = truncation_audit(default_features(), synthetic_panel, cuts)
    assert (report["values_checked"] > 0).all()
    assert report["changed"].sum() == 0, report[report["changed"] > 0]


def test_declared_lookbacks_are_sufficient_and_exact(synthetic_panel):
    report = lookback_audit(default_features(), synthetic_panel, samples=6)
    assert (report["tested"] > 0).all()
    assert report["sufficient"].all(), report[~report["sufficient"]]
    assert report["exact"].all(), report[~report["exact"]]


def _tomorrow_return(x):
    return np.concatenate([x.lr[1:], [np.nan]])


def _centred_average(x):
    return pd.Series(x.lr).rolling(11, center=True).mean().to_numpy()


def _full_sample_zscore(x):
    seen = x.lr[np.isfinite(x.lr)]
    if len(seen) < 2:
        return np.full(x.n, np.nan)
    return (x.lr - seen.mean()) / seen.std()


def _adjusted_log_price(x):
    # what a price chart shows: today's price, and every past price scaled for the splits and
    # dividends that came after it
    total = np.nancumsum(x.lr)
    return np.log(x.close[-1]) - (total[-1] - total)


def _trading_days_left_in_month(x):
    month = pd.Series(x.dates.to_period("M"))
    return month.groupby(month).cumcount(ascending=False).to_numpy(float)


CANARIES = {
    "tomorrow_return": _tomorrow_return,
    "centred_average": _centred_average,
    "full_sample_zscore": _full_sample_zscore,
    "adjusted_log_price": _adjusted_log_price,
    "trading_days_left_in_month": _trading_days_left_in_month,
}


def test_the_audits_catch_classic_leaks(synthetic_panel):
    base = default_features()
    leaky = FeatureSet(base.features + [Feature(name, fn, 1) for name, fn in CANARIES.items()], base.cross_sectional)
    trunc = truncation_audit(leaky, synthetic_panel, ["2003-05-15", "2007-02-14"])
    assert set(trunc.loc[trunc["changed"] > 0, "feature"]) == set(CANARIES)
    look = lookback_audit(leaky, synthetic_panel, samples=4)
    assert set(look.loc[~look["sufficient"], "feature"]) == set(CANARIES)


# ------------------------------------------------------------------ live engine


def test_online_engine_matches_batch_session_by_session(synthetic_panel, synthetic_features):
    dates = dates_of(synthetic_panel)
    features = default_features()
    engine = OnlineFeatureEngine(features).seed(synthetic_panel[synthetic_panel["date"] < dates[1500]])
    for d in dates[1500:1512]:
        live = engine.update(synthetic_panel[synthetic_panel["date"] == d])
        assert live.index.get_level_values("symbol").tolist() == ["AAA", "BBB", "CCC", "DDD"]
        assert same(live.to_numpy(), synthetic_features.loc[live.index].to_numpy())
    # memory is set by the lookback, not by the length of the history
    assert engine.buffered() == 5 * features.lookback


def test_online_engine_matches_batch_through_a_trading_halt(synthetic_panel):
    dates = dates_of(synthetic_panel)
    halted = (synthetic_panel["symbol"] == "BBB") & synthetic_panel["date"].isin(dates[1502:1505])
    panel = synthetic_panel[~halted]
    batch = default_features().compute(panel, benchmark="SPY")
    engine = OnlineFeatureEngine(default_features()).seed(panel[panel["date"] < dates[1500]])
    for d in dates[1500:1520]:
        live = engine.update(panel[panel["date"] == d])
        assert same(live.to_numpy(), batch.loc[live.index].to_numpy())
    assert np.isfinite(batch.loc[(dates[1505], "BBB"), "beta_63"])


def test_online_engine_can_include_the_benchmark_in_its_universe(synthetic_panel):
    dates = dates_of(synthetic_panel)
    universe = ["AAA", "SPY"]
    batch = default_features().compute(synthetic_panel, benchmark="SPY", universe=universe)
    engine = OnlineFeatureEngine(default_features(), universe=universe)
    engine.seed(synthetic_panel[synthetic_panel["date"] < dates[800]])
    for d in dates[800:805]:
        live = engine.update(synthetic_panel[synthetic_panel["date"] == d])
        assert live.index.get_level_values("symbol").tolist() == universe
        assert same(live.to_numpy(), batch.loc[live.index].to_numpy())


def test_online_engine_refuses_sessions_out_of_order(synthetic_panel):
    dates = dates_of(synthetic_panel)
    engine = OnlineFeatureEngine(default_features()).seed(synthetic_panel[synthetic_panel["date"] <= dates[300]])
    with pytest.raises(ValueError, match="in order"):
        engine.update(synthetic_panel[synthetic_panel["date"] == dates[300]])
    with pytest.raises(ValueError, match="one session"):
        engine.update(synthetic_panel[synthetic_panel["date"].isin(dates[301:303])])


# ------------------------------------------------------------------ corporate actions


def insert_split(panel: pd.DataFrame, symbol: str, date: str, ratio: float = 2.0) -> pd.DataFrame:
    """The same economic history, as it would look had the stock also split ``ratio``-for-1 on ``date``."""
    out = panel.copy()
    after = (out["symbol"] == symbol) & (out["date"] >= pd.Timestamp(date))
    for column in ["open", "high", "low", "close", "dividend"]:
        out.loc[after, column] /= ratio
    out.loc[after, "volume"] *= ratio
    out.loc[after & (out["date"] == pd.Timestamp(date)), "split_ratio"] *= ratio
    return out


def test_a_split_changes_no_feature_and_no_label(synthetic_panel, synthetic_features):
    """Prices halve and volume doubles from the split day on. Every per-bar input is unchanged bit
    for bit (halving and doubling are exact in binary floating point), so every value is too."""
    split = insert_split(insert_split(synthetic_panel, "CCC", "2005-06-14"), "SPY", "2007-03-06")
    assert (split["close"] != synthetic_panel["close"]).any()
    computed = default_features().compute(split, benchmark="SPY")
    pd.testing.assert_frame_equal(computed, synthetic_features, check_exact=True)
    for spec in [LabelSpec("forward", 5), LabelSpec("excess", 5), LabelSpec("triple_barrier", 10)]:
        pd.testing.assert_frame_equal(make_labels(split, spec, benchmark="SPY"),
                                      make_labels(synthetic_panel, spec, benchmark="SPY"), check_exact=True)


def test_split_and_dividend_days_give_the_holders_return():
    # a 2-for-1 split goes ex on bar 2 and a $1 dividend on bar 3
    x = prepare(panel_frame([(200, 200, 200, 200, 10, 1, 0), (202, 202, 202, 202, 10, 1, 0),
                             (100, 102, 99, 101, 20, 2, 0), (100, 100, 98, 99, 20, 1, 1.0)]))
    assert x.r_cc[1:] == pytest.approx([202 / 200 - 1, 2 * 101 / 202 - 1, (99 + 1) / 101 - 1])
    assert x.r_oo[1:] == pytest.approx([202 / 200 - 1, 2 * 100 / 202 - 1, (100 + 1) / 100 - 1])
    assert x.r_on[2] == pytest.approx(2 * 100 / 202 - 1) and x.r_id[2] == pytest.approx(101 / 100 - 1)
    assert x.dv[1] == 202 * 10 and x.dv[2] == 101 * 20   # as traded: a split barely moves dollar volume


def test_panel_puts_each_corporate_action_on_the_bar_it_affects(store):
    bars = bars_frame([("2024-01-03", 10, 10, 10, 10, 1), ("2024-01-05", 10, 10, 10, 10, 1),
                       ("2024-01-08", 5, 5, 5, 5, 2), ("2024-01-09", 5, 5, 5, 5, 2)])
    actions = actions_frame([
        ("2024-01-02", DIVIDEND, 9.0),                                   # before the first bar
        ("2024-01-04", DIVIDEND, 0.2),                                   # no bar that day: the next one
        ("2024-01-06", SPLIT, 2.0),                                      # a Saturday: Monday's bar
        ("2024-01-06", DIVIDEND, 0.25), ("2024-01-07", DIVIDEND, 0.05),  # both land on Monday and add up
        ("2024-01-12", DIVIDEND, 0.5),                                   # announced, not yet ex
    ])
    store.ingest(symbol_data("X", bars, actions))
    with Catalog(store.root, corrections=None) as cat:
        panel = load_panel(cat)
        assert len(load_panel(cat, symbols=["X"], end="2024-01-05")) == 2
    assert panel["split_ratio"].tolist() == [1, 1, 2, 1]
    assert panel["dividend"].tolist() == pytest.approx([0, 0.2, 0.3, 0])


def test_panel_as_of_shows_only_what_was_known(store):
    bars = bars_frame([("2024-01-02", 100, 100, 100, 100, 1), ("2024-01-03", 98, 98, 98, 98, 1)])
    store.ingest(symbol_data("X", bars), ingested_at=ts("2024-01-03"))
    store.ingest(symbol_data("X", bars, actions_frame([("2024-01-03", DIVIDEND, 2.0)])), ingested_at=ts("2024-01-10"))
    with Catalog(store.root, corrections=None) as cat:
        assert load_panel(cat, as_of=ts("2024-01-05"))["dividend"].tolist() == [0, 0]
        assert load_panel(cat)["dividend"].tolist() == [0, 2]


# ------------------------------------------------------------------ values


def test_feature_values_match_textbook_formulas_on_plain_prices():
    closes = np.array([100, 102, 101, 105, 104, 108, 107, 110, 109, 111, 108, 112.0])
    x = prepare(closes_panel(closes))
    c = pd.Series(closes)
    lr = np.log(c).diff()

    def check(values, expected, first):
        assert np.isnan(values[:first]).all()
        assert values[first:] == pytest.approx(np.asarray(expected)[first:], rel=1e-9)

    check(lib.last_return(x), c.pct_change(), 1)
    check(lib.total_return(x, days=5), c / c.shift(5) - 1, 5)
    check(lib.momentum_skip(x, days=6, skip=2), c.shift(2) / c.shift(6) - 1, 6)
    check(lib.distance_from_high(x, closes=4), np.log(c / c.rolling(4).max()), 3)
    check(lib.distance_from_low(x, closes=4), np.log(c / c.rolling(4).min()), 3)
    check(lib.moving_average_gap(x, closes=4), np.log(c / c.rolling(4).mean()), 3)
    check(lib.moving_average_cross(x, fast=2, slow=4), np.log(c.rolling(2).mean() / c.rolling(4).mean()), 3)
    log_c = np.log(c)
    check(lib.price_zscore(x, closes=5), (log_c - log_c.rolling(5).mean()) / log_c.rolling(5).std(), 4)
    check(lib.volatility(x, days=5), lr.rolling(5).std() * np.sqrt(252), 5)
    check(lib.downside_volatility(x, days=5), np.sqrt((np.minimum(lr, 0) ** 2).rolling(5).mean()) * np.sqrt(252), 5)
    check(lib.max_return(x, days=3), c.pct_change().rolling(3).max(), 3)
    check(lib.skewness(x, days=6), lr.rolling(6).apply(lambda w: ((w - w.mean()) ** 3).mean() / w.std(ddof=0) ** 3), 6)
    check(lib.log_dollar_volume(x, days=3), np.log((c * 1e6).rolling(3).mean()), 2)
    check(lib.amihud(x, days=3), (c.pct_change().abs() / (c * 1e6)).rolling(3).mean() * 1e9, 3)


def test_rsi_by_hand():
    x = prepare(closes_panel([100, 110, 99, 108.9, 108.9, 108.9, 108.9, 108.9, 108.9]))
    rsi = Feature("rsi_4", partial(lib.rsi, days=4), 5).compute(x)
    up, down = 2 * np.log(1.1), -np.log(0.9)
    assert rsi[4] == pytest.approx(100 * up / (up + down))
    assert rsi[8] == 50.0    # no movement at all
    assert np.isnan(rsi[3])


def test_range_overnight_and_intraday_features():
    rows = [(100, 104, 98, 102, 1e6, 1, 0), (103, 105, 101, 104, 1e6, 1, 0), (103, 106, 100, 101, 1e6, 1, 0)]
    x = prepare(panel_frame(rows))
    assert lib.parkinson(x, days=3)[2] == pytest.approx(
        np.sqrt(np.mean(np.log([104 / 98, 105 / 101, 106 / 100]) ** 2) / (4 * np.log(2))) * np.sqrt(252))
    assert lib.last_gap(x)[1:] == pytest.approx([103 / 102 - 1, 103 / 104 - 1])
    assert lib.overnight_mean(x, days=2)[2] == pytest.approx((103 / 102 + 103 / 104) / 2 - 1)
    assert lib.intraday_mean(x, days=3)[2] == pytest.approx((102 / 100 + 104 / 103 + 101 / 103) / 3 - 1)


def test_market_features_match_a_regression(rng):
    market = closes_panel(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 40))), symbol="SPY")
    stock = closes_panel(50 * np.exp(np.cumsum(rng.normal(0, 0.02, 40))), symbol="X")
    x = prepare(stock, Market.from_frame(market))
    s, m = x.lr[-10:], x.mkt_lr[-10:]
    slope, intercept = np.polyfit(m, s, 1)
    residual = s - (slope * m + intercept)
    assert lib.beta(x, days=10)[-1] == pytest.approx(slope)
    assert lib.correlation(x, days=10)[-1] == pytest.approx(np.corrcoef(s, m)[0, 1])
    assert lib.idiosyncratic_volatility(x, days=10)[-1] == pytest.approx(np.sqrt(residual @ residual / 8) * np.sqrt(252))
    assert lib.relative_return(x, days=10)[-1] == pytest.approx((s - m).sum())


def test_market_return_is_summed_across_a_symbols_missing_days():
    days = pd.bdate_range("2024-01-01", periods=7).as_unit("ns").to_numpy()
    market = Market(days[:6], np.array([np.nan, 0.01, 0.02, -0.01, 0.03, 0.005]))
    out = align_market(days[[0, 1, 4, 5]], market)          # halted on days 2 and 3
    assert np.isnan(out[0]) and out[1:] == pytest.approx([0.01, 0.02 - 0.01 + 0.03, 0.005])
    out = align_market(days[[4, 5, 6]], market)             # day 6: the benchmark has no bar
    assert np.isnan(out[[0, 2]]).all() and out[1] == 0.005


def test_calendar_features_use_calendar_days():
    x = prepare(closes_panel(range(1, 6), start="2024-01-29"))   # Monday 29 January to Friday 2 February
    assert lib.day_of_week(x).tolist() == [0, 1, 2, 3, 4]
    assert lib.days_to_month_end(x).tolist() == [2, 1, 0, 28, 27]


# ------------------------------------------------------------------ the feature set


def test_cross_sectional_ranks(synthetic_features):
    rank, base = synthetic_features["vol_63_csr"], synthetic_features["vol_63"]
    assert (rank.isna() == base.isna()).all()
    rank = rank.dropna()
    assert rank.between(0, 1, inclusive="right").all()
    assert (rank.groupby(level="date").max() == 1).all()
    top = base.dropna().groupby(level="date").idxmax()
    assert (synthetic_features.loc[top.tolist(), "vol_63_csr"] == 1).all()


def _total_return_rewritten(x, days):
    return np.exp(rolling_sum(x.lr, days)) - 1


def test_fingerprint_changes_with_code_parameters_and_lookback():
    def one(days=5, lookback=6, fn=lib.total_return) -> str:
        return FeatureSet([Feature("ret", partial(fn, days=days), lookback, params=(("days", days),))]).fingerprint

    base = one()
    assert one() == base and default_features().fingerprint == default_features().fingerprint
    assert one(days=6) != base
    assert one(lookback=7) != base
    assert one(fn=_total_return_rewritten) != base


def test_feature_set_refuses_mistakes():
    f = Feature("a", lib.last_return, 2)
    with pytest.raises(ValueError, match="unique"):
        FeatureSet([f, f])
    with pytest.raises(ValueError, match="time-series"):
        FeatureSet([f], [CrossSectional("b")])
    x = prepare(closes_panel([1, 2, 3, 4]))
    with pytest.raises(ValueError, match="shape"):
        Feature("bad", lambda x: np.zeros(3), 1).compute(x)
    assert np.isnan(Feature("inf", lambda x: np.full(x.n, np.inf), 1).compute(x)).all()
    assert np.isnan(Feature("beta", partial(lib.beta, days=2), 3, needs_market=True).compute(x)).all()


def test_feature_output_is_a_private_copy():
    x = prepare(closes_panel([1, 2, 0, 4]))           # a zero close makes the next return infinite
    before = x.r_cc.copy()
    assert np.isnan(Feature("raw", lambda x: x.r_cc, 2).compute(x)[3])
    assert same(x.r_cc, before)                       # the shared input keeps its infinity
    frozen = np.full(x.n, np.inf)
    frozen.flags.writeable = False                    # as pandas copy-on-write can hand back
    assert np.isnan(Feature("frozen", lambda x: frozen, 1).compute(x)).all()


def test_subset_and_describe():
    features = default_features()
    small = features.subset(["ret_5", "ret_5_csr", "beta_63_csr"])
    assert small.names == ["ret_5", "ret_5_csr"]       # a rank needs its base feature
    table = features.describe()
    assert len(table) == len(features.names) == 39 and table["lookback"].max() == features.lookback == 253
