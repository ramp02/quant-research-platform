import numpy as np
import pandas as pd
import pytest

from quantlab.data import yahoo
from quantlab.data.schema import DIVIDEND, SPLIT

from conftest import actions_frame, bars_frame, yahoo_view


def test_round_trip_through_yahoos_format_recovers_as_traded_data():
    from quantlab.data.sources import SyntheticSource

    full_bars, full_actions = SyntheticSource(seed=3, split_above=120).history("ROUND")
    bars = full_bars[(full_bars["date"] >= "2000-01-01") & (full_bars["date"] <= "2024-12-31")].reset_index(drop=True)
    actions = full_actions[full_actions["date"] <= "2024-12-31"].reset_index(drop=True)
    assert (actions["kind"] == SPLIT).sum() >= 1, "fixture should contain splits"

    history, splits, dividends = yahoo_view(bars, actions)
    data = yahoo.normalize("ROUND", "2000-01-01", "2024-12-31", history, splits, dividends)

    for c in ["open", "high", "low", "close"]:
        np.testing.assert_allclose(data.bars[c], bars[c], rtol=1e-6)
    np.testing.assert_array_equal(data.bars["volume"], bars["volume"])
    assert list(data.bars["date"]) == list(bars["date"])
    pd.testing.assert_frame_equal(
        data.actions.sort_values(["date", "kind"]).reset_index(drop=True)[["date", "kind"]],
        actions.sort_values(["date", "kind"]).reset_index(drop=True)[["date", "kind"]])
    np.testing.assert_allclose(data.actions.sort_values(["date", "kind"])["value"],
                               actions.sort_values(["date", "kind"])["value"], rtol=1e-6)
    assert data.checks["vendor_adj_close_max_rel_error"] < 1e-9


def test_aapl_2020_split_is_undone():
    """Yahoo reports AAPL's 28 Aug 2020 close as 124.8075; it really closed at 499.23 (4-for-1 on 31 Aug)."""
    tz = "America/New_York"
    history = pd.DataFrame(
        {"Open": [126.0125, 127.58], "High": [126.4425, 131.0], "Low": [124.5775, 126.0],
         "Close": [124.8075, 129.04], "Adj Close": [122.0, 126.1], "Volume": [187_630_000, 225_702_700]},
        index=pd.DatetimeIndex(["2020-08-28", "2020-08-31"]).tz_localize(tz))
    splits = pd.Series([4.0], index=pd.DatetimeIndex(["2020-08-31 09:30"]).tz_localize(tz))
    dividends = pd.Series([0.205], index=pd.DatetimeIndex(["2020-08-07 09:30"]).tz_localize(tz))
    data = yahoo.normalize("AAPL", "2020-08-28", "2020-08-31", history, splits, dividends)

    assert data.bars["close"].tolist() == pytest.approx([499.23, 129.04])
    assert data.bars["volume"].tolist() == [46_907_500, 225_702_700]
    dividend = data.actions[data.actions["kind"] == DIVIDEND]["value"].item()
    assert dividend == pytest.approx(0.82)  # the as-traded dividend, before the split


def test_dates_come_from_the_exchanges_local_day():
    tz = "America/New_York"
    history = pd.DataFrame({"Open": [1.0], "High": [1.0], "Low": [1.0], "Close": [1.0], "Adj Close": [1.0],
                            "Volume": [10]}, index=pd.DatetimeIndex(["2024-03-01 00:00"]).tz_localize(tz))
    data = yahoo.normalize("X", "2024-03-01", "2024-03-01", history, pd.Series(dtype=float), pd.Series(dtype=float))
    assert data.bars["date"].tolist() == [pd.Timestamp("2024-03-01")]


def test_empty_history_still_returns_actions():
    tz = "America/New_York"
    splits = pd.Series([2.0], index=pd.DatetimeIndex(["2010-01-04 09:30"]).tz_localize(tz))
    data = yahoo.normalize("X", "2024-01-01", "2024-01-31", pd.DataFrame(), splits, pd.Series(dtype=float))
    assert data.bars.empty
    assert data.actions["kind"].tolist() == [SPLIT]


def test_window_trims_extra_rows_and_drops_missing_closes():
    tz = "America/New_York"
    idx = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03"]).tz_localize(tz)
    history = pd.DataFrame({"Open": [1, 2, 3.0], "High": [1, 2, 3.0], "Low": [1, 2, 3.0],
                            "Close": [1, np.nan, 3.0], "Adj Close": [1, np.nan, 3.0], "Volume": [1, 2, 3]}, index=idx)
    data = yahoo.normalize("X", "2024-01-02", "2024-01-03", history, pd.Series(dtype=float), pd.Series(dtype=float))
    assert data.bars["date"].tolist() == [pd.Timestamp("2024-01-03")]


def test_vendor_check_detects_a_dividend_the_vendor_did_not_apply():
    bars = bars_frame([("2024-01-01", 100, 100, 100, 100, 1), ("2024-01-02", 99, 99, 99, 99, 1)])
    actions = actions_frame([("2024-01-02", DIVIDEND, 1.0)])
    history, splits, dividends = yahoo_view(bars, actions)
    history["Adj Close"] = history["Close"]  # vendor ignored the dividend
    data = yahoo.normalize("X", "2024-01-01", "2024-01-02", history, splits, dividends)
    assert data.checks["vendor_adj_close_max_rel_error"] == pytest.approx(0.01, rel=1e-6)


@pytest.mark.network
def test_live_yahoo_aapl():
    from quantlab.data.yahoo import YahooSource

    data = YahooSource(pause_seconds=0).fetch("AAPL", pd.Timestamp("2020-08-03"), pd.Timestamp("2020-09-04"))
    closes = data.bars.set_index("date")["close"]
    assert closes[pd.Timestamp("2020-08-28")] == pytest.approx(499.23, abs=0.01)
    assert closes[pd.Timestamp("2020-08-31")] == pytest.approx(129.04, abs=0.01)
    dividend = data.actions[(data.actions["kind"] == DIVIDEND) & (data.actions["date"] == "2020-08-07")]
    assert dividend["value"].item() == pytest.approx(0.82, abs=1e-6)
    assert data.checks["vendor_adj_close_max_rel_error"] < 1e-5
