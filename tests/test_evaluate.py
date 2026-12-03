"""The information coefficient, its Newey-West t-statistic, and the statistical leak test: on random
walks no feature may predict the label, while a leak shows up at once."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlab.dataset import build
from quantlab.evaluate import daily_ic, ic_summary, newey_west_t
from quantlab.features import default_features
from quantlab.labels import LabelSpec

from conftest import gbm_panel


def cross_section(rng, dates: int = 20, names: int = 8) -> pd.DataFrame:
    index = pd.MultiIndex.from_product([pd.bdate_range("2024-01-01", periods=dates), [f"S{i}" for i in range(names)]],
                                       names=["date", "symbol"])
    frame = pd.DataFrame({"a": rng.standard_normal(len(index)), "b": rng.integers(0, 3, len(index)).astype(float),
                          "c": 1.0}, index=index)
    frame["label"] = 0.5 * frame["a"] + rng.standard_normal(len(index))
    return frame


def test_daily_ic_is_the_cross_sectional_spearman_correlation(rng):
    frame = cross_section(rng)
    ic = daily_ic(frame, ["a", "b"])
    for date, day in frame.groupby(level="date"):
        for f in ["a", "b"]:     # Spearman: the correlation of the ranks, ties sharing their average rank
            expected = np.corrcoef(day[f].rank(), day["label"].rank())[0, 1]
            assert ic.loc[date, f] == pytest.approx(expected, abs=1e-12)
    assert len(ic) == 20
    first = frame.index[0][0]
    thin = frame.drop(index=[(first, s) for s in ["S0", "S1", "S2", "S3"]])
    assert first not in daily_ic(thin, ["a"]).index            # fewer than five names that day


def test_newey_west_t_by_hand():
    x = np.array([0.02, -0.01, 0.03, 0.01, 0.00, 0.04])
    e, n = x - x.mean(), len(x)
    g0, g1, g2 = e @ e / n, e[1:] @ e[:-1] / n, e[2:] @ e[:-2] / n
    assert newey_west_t(x, 2) == pytest.approx(x.mean() / np.sqrt((g0 + 2 * (2 / 3) * g1 + 2 * (1 / 3) * g2) / n))
    assert newey_west_t(x, 0) == pytest.approx(x.mean() / (x.std() / np.sqrt(n)))
    assert np.isnan(newey_west_t([1.0], 3))


def test_overlapping_observations_get_wider_standard_errors(rng):
    sums = pd.Series(rng.standard_normal(5000)).rolling(10).sum().dropna().to_numpy() + 0.3
    assert newey_west_t(sums, 9) < newey_west_t(sums, 0) / 2


def test_ic_summary_orders_features_by_significance(rng):
    table = ic_summary(cross_section(rng, dates=60), ["b", "c", "a"], horizon=1)
    assert table["feature"].tolist() == ["a", "b", "c"]
    assert table.loc[0, "mean_ic"] > 0.2 and table.loc[0, "positive"] > 0.8
    assert np.isnan(table.loc[2, "mean_ic"]) and table.loc[2, "dates"] == 0   # constant across names


@pytest.fixture(scope="module")
def random_walks():
    panel = gbm_panel(symbols=30, days=900, seed=2024)
    return build(panel, default_features(), LabelSpec("forward", 5), benchmark="SPY")


def test_no_feature_predicts_a_random_walk(random_walks):
    table = ic_summary(random_walks.frame, random_walks.features, horizon=5)
    calendar = {"day_of_week", "month", "days_to_month_end"}      # the same for every stock on a date
    assert set(table.loc[table["dates"] == 0, "feature"]) == calendar
    tested = table[table["dates"] > 0]
    assert len(tested) == 36 and (tested["dates"] > 600).all()
    assert tested["t_stat"].abs().max() < 4, tested.head()


def test_the_leak_test_has_power(random_walks):
    frame = random_walks.frame.copy()
    by_symbol = frame.groupby(level="symbol")
    # a label entered at the decision bar's own open, one bar early: it now contains that day's
    # open-to-close move, which the last day's return also contains
    frame["early_label"] = by_symbol["ret"].shift(1)
    # a feature that reads the next close
    frame["tomorrow"] = by_symbol["ret_1"].shift(-1)
    assert ic_summary(frame, ["ret_1"], horizon=5, label="early_label")["t_stat"].iloc[0] > 10
    assert ic_summary(frame, ["tomorrow"], horizon=5)["t_stat"].iloc[0] > 10
