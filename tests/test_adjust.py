import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quantlab.data import adjust
from quantlab.data.schema import DIVIDEND, SPLIT

from conftest import actions_frame, bars_frame


def closes(*values):
    days = pd.bdate_range("2024-01-01", periods=len(values))
    return bars_frame([(d, c, c, c, c, 1000) for d, c in zip(days, values)])


def test_no_actions_means_no_adjustment():
    bars = closes(10, 11, 12)
    out = adjust.adjusted(bars, actions_frame([]))
    assert out["adj_close"].tolist() == [10, 11, 12]
    assert out["adj_volume"].tolist() == [1000, 1000, 1000]


def test_split_scales_earlier_prices_down_and_volume_up():
    bars = closes(400, 404, 101, 102)                     # 4-for-1 on the third day
    actions = actions_frame([("2024-01-03", SPLIT, 4.0)])
    out = adjust.adjusted(bars, actions)
    assert out["adj_close"].tolist() == pytest.approx([100, 101, 101, 102])
    assert out["adj_volume"].tolist() == [4000, 4000, 1000, 1000]


def test_dividend_factor_uses_close_before_ex_date():
    bars = closes(100, 100, 98, 99)                       # 2.00 dividend goes ex on day 3
    actions = actions_frame([("2024-01-03", DIVIDEND, 2.0)])
    out = adjust.adjusted(bars, actions)
    factor = 1 - 2.0 / 100
    assert out["adj_close"].tolist() == pytest.approx([100 * factor, 100 * factor, 98, 99])
    # holding through the ex-date: 100 -> 98 price + 2 cash = 0% total return
    assert out["adj_close"].iloc[2] / out["adj_close"].iloc[1] == pytest.approx(1.0)


def test_actions_on_non_trading_days_apply_to_bars_before_them():
    bars = bars_frame([(d, c, c, c, c, 1) for d, c in
                       [("2024-01-04", 100), ("2024-01-05", 100), ("2024-01-08", 50)]])  # Thu, Fri, Mon
    actions = actions_frame([("2024-01-06", SPLIT, 2.0)])  # a Saturday ex-date
    out = adjust.adjusted(bars, actions)
    assert out["adj_close"].tolist() == pytest.approx([50, 50, 50])


def test_dividend_on_the_same_day_as_a_split_is_priced_on_the_post_split_basis():
    bars = closes(200, 99)                                # 2-for-1 and a 1.00 dividend on day 2
    actions = actions_frame([("2024-01-02", SPLIT, 2.0), ("2024-01-02", DIVIDEND, 1.0)])
    out = adjust.adjusted(bars, actions)
    # 1 share at 200 becomes 2 shares at 99 plus 2 x 1.00 cash: 200 -> 200, a 0% return
    assert out["adj_close"].iloc[1] / out["adj_close"].iloc[0] == pytest.approx(1.0)


def test_dividend_before_first_bar_is_ignored():
    bars = closes(100, 101)
    actions = actions_frame([("2023-06-01", DIVIDEND, 1.0)])
    assert adjust.adjusted(bars, actions)["adj_close"].tolist() == [100, 101]


def test_input_order_does_not_matter():
    bars = closes(100, 50, 51, 49)
    actions = actions_frame([("2024-01-04", DIVIDEND, 1.0), ("2024-01-02", SPLIT, 2.0)])
    a = adjust.adjusted(bars, actions)
    b = adjust.adjusted(bars.iloc[::-1], actions.iloc[::-1])
    assert np.allclose(a["adj_close"], b["adj_close"])


@settings(max_examples=200, deadline=None)
@given(
    returns=st.lists(st.floats(-0.2, 0.2), min_size=3, max_size=40),
    events=st.lists(st.tuples(st.integers(1, 39), st.sampled_from([SPLIT, DIVIDEND]),
                              st.floats(0.01, 0.05), st.sampled_from([2.0, 3.0, 1.5, 0.5])), max_size=6),
)
def test_adjusted_returns_follow_the_crsp_convention(returns, events):
    """Property: with split ratio s and dividend D going ex on day t (D on the post-split basis),
    adj_t / adj_(t-1) = s * C_t / (C_(t-1) - s * D), and plain C_t / C_(t-1) on other days."""
    n = len(returns)
    days = pd.bdate_range("2024-01-01", periods=n)
    events = {(i, kind): (yield_, ratio) for i, kind, yield_, ratio in events if i < n}

    close = np.empty(n)
    price = 100.0
    actions = []
    for i in range(n):
        if (i, SPLIT) in events:
            ratio = events[(i, SPLIT)][1]
            actions.append((days[i], SPLIT, ratio))
            price /= ratio
        if (i, DIVIDEND) in events:
            dividend = price * events[(i, DIVIDEND)][0]
            actions.append((days[i], DIVIDEND, dividend))
            price -= dividend
        price *= 1 + returns[i]
        close[i] = price
    bars = bars_frame([(d, c, c, c, c, 100) for d, c in zip(days, close)])
    adj = adjust.adjusted(bars, actions_frame(actions))["adj_close"].to_numpy()

    for i in range(1, n):
        s = events[(i, SPLIT)][1] if (i, SPLIT) in events else 1.0
        d = next((v for day, k, v in actions if day == days[i] and k == DIVIDEND), 0.0)
        assert adj[i] / adj[i - 1] == pytest.approx(s * close[i] / (close[i - 1] - s * d), rel=1e-9)
