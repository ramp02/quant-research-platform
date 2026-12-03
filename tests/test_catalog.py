import numpy as np
import pandas as pd
import pytest

from quantlab.data import adjust
from quantlab.data.catalog import Catalog
from quantlab.data.schema import DIVIDEND, SPLIT

from conftest import actions_frame, bars_frame, symbol_data, ts


@pytest.fixture
def filled(store, source):
    for symbol in ["AAA", "BBB", "CCC"]:
        store.ingest(source.fetch(symbol, "2000-01-01", "2024-12-31"), source="synthetic")
    return store


def test_empty_store_has_empty_views(tmp_path):
    with Catalog(tmp_path / "nothing") as cat:
        for view in ["bars", "actions", "adjusted", "returns", "bars_history"]:
            assert cat.sql(f"SELECT count(*) AS n FROM {view}")["n"].item() == 0


def test_sql_adjustment_matches_the_reference_implementation(filled):
    with Catalog(filled.root) as cat:
        for symbol in ["AAA", "BBB", "CCC"]:
            sql = cat.sql("SELECT * FROM adjusted WHERE symbol = ? ORDER BY date", [symbol])
            ref = adjust.adjusted(filled.bars(symbol), filled.actions(symbol))
            for c in ["adj_open", "adj_high", "adj_low", "adj_close", "adj_volume"]:
                np.testing.assert_allclose(sql[c].to_numpy(float), ref[c].to_numpy(float), rtol=1e-12)


def test_synthetic_data_has_splits_so_the_comparison_means_something(filled):
    with Catalog(filled.root) as cat:
        n = cat.sql("SELECT count(*) AS n FROM actions WHERE kind = 'split' AND date >= '2000-01-01'")["n"].item()
    assert n >= 1


def test_returns_view_is_a_holders_exact_total_return(filled):
    with Catalog(filled.root) as cat:
        for symbol in ["AAA", "BBB"]:
            r = cat.sql("SELECT * FROM returns WHERE symbol = ? ORDER BY date", [symbol])
            bars, actions = filled.bars(symbol), filled.actions(symbol)
            close = bars.set_index("date")["close"]
            split = actions[actions["kind"] == SPLIT].groupby("date")["value"].prod().reindex(close.index).fillna(1)
            cash = actions[actions["kind"] == DIVIDEND].groupby("date")["value"].sum().reindex(close.index).fillna(0)
            expected = split * (close + cash) / close.shift() - 1
            assert np.isnan(r["simple_return"].iloc[0])
            np.testing.assert_allclose(r["simple_return"].iloc[1:], expected.iloc[1:], rtol=1e-10, atol=1e-14)
            np.testing.assert_allclose(r["log_return"].iloc[1:], np.log1p(expected.iloc[1:]), rtol=1e-10, atol=1e-14)


def test_total_return_on_split_and_dividend_days(store):
    bars = bars_frame([("2024-01-02", 200, 200, 200, 200, 10), ("2024-01-03", 101, 101, 101, 101, 20),
                       ("2024-01-04", 99, 99, 99, 99, 20), ("2024-01-08", 100, 100, 100, 100, 20)])
    actions = actions_frame([("2024-01-03", SPLIT, 2.0), ("2024-01-04", DIVIDEND, 1.0),
                             ("2024-01-06", DIVIDEND, 0.5)])        # a Saturday ex-date counts on Monday
    store.ingest(symbol_data("X", bars, actions))
    with Catalog(store.root, corrections=None) as cat:
        r = cat.sql("SELECT simple_return FROM returns ORDER BY date")["simple_return"].tolist()
    assert r[1:] == pytest.approx([2 * 101 / 200 - 1, (99 + 1) / 101 - 1, (100 + 0.5) / 99 - 1])


def test_split_and_dividend_end_to_end_in_sql(store):
    bars = bars_frame([("2024-01-02", 200, 200, 200, 200, 10), ("2024-01-03", 100, 100, 100, 100, 20),
                       ("2024-01-04", 99, 99, 99, 99, 20)])
    actions = actions_frame([("2024-01-03", SPLIT, 2.0), ("2024-01-04", DIVIDEND, 1.0)])
    store.ingest(symbol_data("X", bars, actions))
    with Catalog(store.root) as cat:
        adj = cat.sql("SELECT adj_close, adj_volume FROM adjusted ORDER BY date")
    assert adj["adj_close"].tolist() == pytest.approx([99, 99, 99])
    assert adj["adj_volume"].tolist() == pytest.approx([20, 20, 20])


def test_adjustment_as_of_a_past_time_ignores_later_dividends(store):
    bars = bars_frame([("2024-01-02", 100, 100, 100, 100, 1), ("2024-01-03", 98, 98, 98, 98, 1)])
    store.ingest(symbol_data("X", bars), ingested_at=ts("2024-01-03"))
    store.ingest(symbol_data("X", bars, actions_frame([("2024-01-03", DIVIDEND, 2.0)])),
                 ingested_at=ts("2024-01-10"))
    with Catalog(store.root) as cat:
        before = cat.sql("SELECT adj_close FROM adjusted_asof('2024-01-05 00:00:00+00'::TIMESTAMPTZ) ORDER BY date")
        now = cat.sql("SELECT adj_close FROM adjusted ORDER BY date")
    assert before["adj_close"].tolist() == pytest.approx([100, 98])
    assert now["adj_close"].tolist() == pytest.approx([98, 98])


def test_corrections_remove_and_add_actions(store, tmp_path):
    bars = bars_frame([("2024-01-02", 100, 100, 100, 100, 1), ("2024-01-03", 98, 98, 98, 98, 1),
                       ("2024-01-04", 97, 97, 97, 97, 1)])
    store.ingest(symbol_data("X", bars, actions_frame([("2024-01-03", DIVIDEND, 2.0),
                                                       ("2024-01-04", DIVIDEND, 2.0)])))
    corrections = tmp_path / "fixes.csv"
    corrections.write_text(
        "# test fixes\n"
        "symbol,date,kind,value,reason\n"
        "X,2024-01-04,dividend,,duplicate\n"
        "X,2024-01-03,dividend,1.0,\"wrong amount, see filing\"\n")
    with Catalog(store.root, corrections=corrections) as cat:
        actions = cat.sql("SELECT date, value FROM actions ORDER BY date")
        vendor = cat.sql("SELECT count(*) AS n FROM vendor_actions_asof('9999-01-01 00:00:00+00'::TIMESTAMPTZ)")
    assert actions["value"].tolist() == [1.0]
    assert vendor["n"].item() == 2


def test_packaged_corrections_load():
    from quantlab.data.catalog import DEFAULT_CORRECTIONS, load_corrections

    fixes = load_corrections(DEFAULT_CORRECTIONS)
    assert {"symbol", "date", "kind", "value", "reason"} <= set(fixes.columns)
    assert ((fixes["symbol"] == "KO") & fixes["value"].isna()).any()


def test_prices_wide_table(filled):
    with Catalog(filled.root) as cat:
        wide = cat.prices(["AAA", "CCC"], start="2024-01-01", end="2024-03-31")
        raw = cat.prices(["AAA"], start="2024-01-01", end="2024-03-31", column="close")
        with pytest.raises(ValueError):
            cat.prices(column="close; DROP TABLE x")
    assert list(wide.columns) == ["AAA", "CCC"]
    assert wide.index.min() >= pd.Timestamp("2024-01-01")
    assert wide.index.max() <= pd.Timestamp("2024-03-31")
    assert wide.notna().all().all()
    assert len(raw) == len(wide)


def test_prices_as_of(store):
    bars = bars_frame([("2024-01-02", 100, 100, 100, 100, 1)])
    store.ingest(symbol_data("X", bars), ingested_at=ts("2024-01-03"))
    store.ingest(symbol_data("X", bars_frame([("2024-01-02", 100, 100, 100, 101, 1)])), ingested_at=ts("2024-01-09"))
    with Catalog(store.root) as cat:
        assert cat.prices(as_of="2024-01-05")["X"].tolist() == [100]
        assert cat.prices()["X"].tolist() == [101]


def test_refresh_picks_up_a_store_that_was_empty(store):
    with Catalog(store.root) as cat:
        assert cat.sql("SELECT count(*) AS n FROM bars")["n"].item() == 0
        store.ingest(symbol_data("X", bars_frame([("2024-01-02", 1, 1, 1, 1, 1)])))
        cat.refresh()
        assert cat.sql("SELECT count(*) AS n FROM bars")["n"].item() == 1
