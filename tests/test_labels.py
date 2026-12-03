"""Labels: entered at the open after the decision, through splits and dividends, never reading past
the date they say they are known (``t1``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlab.labels import LabelSpec, make_labels, uniqueness

from conftest import closes_panel, panel_frame


def test_forward_label_enters_at_the_next_open_and_compounds_splits_and_dividends():
    #        bar  0   1   2   3   4 (2-for-1)  5 ($0.10 dividend)  6    7
    opens = [10, 10, 11, 12, 6.5, 6.6, 7.0, 7.2]
    rows = [(o, o, o, o, 1000, 1.0, 0.0) for o in opens]
    rows[4] = (6.5, 6.5, 6.5, 6.5, 2000, 2.0, 0.0)
    rows[5] = (6.6, 6.6, 6.6, 6.6, 2000, 1.0, 0.1)
    panel = panel_frame(rows)
    labels = make_labels(panel, LabelSpec("forward", horizon=3))
    dates = panel["date"].tolist()
    # bar 0 buys one share at open 1 ($10): by open 4 it is two shares at $6.50
    # bar 1 buys at open 2 ($11): two shares at open 5, each $6.60 plus a $0.10 dividend
    # bar 2 buys at open 3 ($12): the dividend is reinvested at open 5, then held to open 6
    assert labels["ret"].iloc[:3].tolist() == pytest.approx(
        [2 * 6.5 / 10 - 1, 2 * 6.7 / 11 - 1, 2 * (6.7 / 6.6) * 7.0 / 12 - 1])
    assert labels["entry"].iloc[0] == dates[1] and labels["t1"].iloc[0] == dates[4]
    assert (labels["label"] == labels["ret"]).iloc[:4].all()
    # the last horizon + 1 bars have no exit open yet
    assert labels["label"].iloc[-4:].isna().all() and (labels["exit_bar"].iloc[-4:] == -1).all()
    assert labels["t1"].iloc[-4:].isna().all()


def triple_barrier_reference(frame: pd.DataFrame, horizon: int, upper: float, lower: float, vol_window: int):
    """Plain loops over prices, written separately from the vectorised version."""
    o, c = frame["open"].to_numpy(), frame["close"].to_numpy()
    s, d = frame["split_ratio"].to_numpy(), frame["dividend"].to_numpy()
    n = len(frame)
    daily = [np.nan] + [np.log(s[j] * (c[j] + d[j]) / c[j - 1]) for j in range(1, n)]
    out = []
    for i in range(n):
        if i < vol_window or i + 1 + horizon > n - 1:
            out.append((np.nan, np.nan, -1))
            continue
        sigma = np.std(daily[i - vol_window + 1: i + 1], ddof=1) * np.sqrt(horizon)
        wealth, result = 1.0, None
        for k in range(horizon):
            j = i + 2 + k                                   # the open the position can exit at
            wealth *= s[j] * (o[j] + d[j]) / o[j - 1]
            if np.log(wealth) >= upper * sigma:
                result = (1.0, wealth - 1, j)
                break
            if np.log(wealth) <= -lower * sigma:
                result = (-1.0, wealth - 1, j)
                break
        out.append(result or (np.sign(np.log(wealth)), wealth - 1, i + 1 + horizon))
    return out


@pytest.mark.parametrize("upper, lower", [(1.0, 1.0), (2.0, 0.5)])
def test_triple_barrier_matches_a_plain_loop(synthetic_panel, upper, lower):
    aaa = synthetic_panel[synthetic_panel["symbol"] == "AAA"].reset_index(drop=True)
    assert (aaa["split_ratio"] != 1).any() and (aaa["dividend"] > 0).sum() >= 20
    labels = make_labels(aaa, LabelSpec("triple_barrier", 10, upper, lower, 21))
    expected = triple_barrier_reference(aaa, 10, upper, lower, 21)
    label, ret, exit_bar = (np.array(v) for v in zip(*expected))
    assert np.array_equal(labels["label"].to_numpy(), label, equal_nan=True)
    assert np.array_equal(labels["exit_bar"].to_numpy(), exit_bar)
    assert np.allclose(labels["ret"].to_numpy(), ret, rtol=1e-12, equal_nan=True)
    held = exit_bar - np.arange(len(aaa)) - 1
    assert {1, -1} <= set(label[held < 10]) and (held == 10).any()   # both barriers and the time limit


@pytest.mark.parametrize("spec", [LabelSpec("forward", 10), LabelSpec("triple_barrier", 10)])
def test_a_label_reads_nothing_after_t1(synthetic_panel, spec, rng):
    aaa = synthetic_panel[synthetic_panel["symbol"] == "AAA"].reset_index(drop=True)
    labels = make_labels(aaa, spec)
    for i in rng.choice(np.arange(30, len(aaa) - 20), size=8, replace=False):
        row = labels.iloc[i]
        later = aaa["date"] > row["t1"]
        scrambled = aaa.copy()
        scrambled.loc[later, ["open", "high", "low", "close"]] *= rng.uniform(0.5, 1.5, (int(later.sum()), 1))
        scrambled.loc[later, "split_ratio"] = 3.0
        again = make_labels(scrambled, spec).iloc[i]
        assert (again["label"], again["ret"], again["t1"]) == (row["label"], row["ret"], row["t1"])
        # while the exit bar itself does matter
        moved = aaa.copy()
        moved.loc[aaa["date"] == row["t1"], "open"] *= 1.1
        assert make_labels(moved, spec).iloc[i]["ret"] != row["ret"]


def test_excess_and_demeaned_labels(synthetic_panel):
    forward = make_labels(synthetic_panel, LabelSpec("forward", 5), benchmark="SPY")
    excess = make_labels(synthetic_panel, LabelSpec("excess", 5), benchmark="SPY")
    demeaned = make_labels(synthetic_panel, LabelSpec("demeaned", 5), benchmark="SPY")
    assert forward.index.get_level_values("symbol").unique().tolist() == ["AAA", "BBB", "CCC", "DDD"]
    spy = make_labels(synthetic_panel, LabelSpec("forward", 5), universe=["SPY"]).droplevel("symbol")["ret"]
    expected = forward["ret"].to_numpy() - spy.reindex(forward.index.get_level_values("date")).to_numpy()
    assert np.allclose(excess["label"], expected, rtol=0, atol=1e-12, equal_nan=True)
    assert excess["label"].notna().sum() > 9000
    assert (excess["ret"].dropna() == forward["ret"].dropna()).all()
    assert demeaned["label"].groupby(level="date").sum().abs().max() < 1e-12
    by_date = forward["ret"].groupby(level="date").transform("mean")
    assert np.allclose(demeaned["label"], forward["ret"] - by_date, equal_nan=True)


def test_uniqueness_by_hand():
    # label A is exposed to bars 1 to 3, B to bars 2 to 4, C to bar 5 alone
    u = uniqueness(entry=np.array([0, 1, 4]), exit_=np.array([3, 4, 5]), n=6)
    # bars 1..5 are covered by 1, 2, 2, 1 and 1 labels
    assert u.tolist() == pytest.approx([(1 + 1 / 2 + 1 / 2) / 3, (1 / 2 + 1 / 2 + 1) / 3, 1.0])


def test_overlapping_daily_labels_are_each_worth_one_over_h():
    n, h = 200, 10
    entry = np.arange(n - 1 - h) + 1
    u = uniqueness(entry, entry + h, n)
    assert u[h:-h] == pytest.approx(1 / h)
    assert u[0] > 1 / h and u[-1] > 1 / h       # the ends overlap fewer labels


def test_label_spec_validates_and_names_itself():
    assert LabelSpec("forward", 5).name == "forward_5"
    assert LabelSpec("triple_barrier", 10, 2, 1).name == "triple_barrier_10_2_1_21"
    assert LabelSpec("excess", 21).to_dict()["horizon"] == 21
    for bad in [dict(kind="sideways"), dict(horizon=0), dict(upper=0)]:
        with pytest.raises(ValueError):
            LabelSpec(**bad)
    with pytest.raises(ValueError, match="benchmark"):
        make_labels(closes_panel(range(1, 20)), LabelSpec("excess", 2))
