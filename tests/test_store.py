import pandas as pd
import pytest

from quantlab.data.catalog import Catalog
from quantlab.data.schema import DIVIDEND, SPLIT
from quantlab.data.store import ParquetStore

from conftest import actions_frame, bars_frame, symbol_data, ts

BARS = [
    ("2024-01-02", 10, 11, 9, 10.5, 100),
    ("2024-01-03", 10.5, 12, 10, 11.0, 200),
    ("2024-01-04", 11, 11.5, 10.5, 11.2, 300),
]


def test_first_ingest_writes_everything(store):
    r = store.ingest(symbol_data("ABC", bars_frame(BARS)), ingested_at=ts("2024-01-05"))
    assert (r.bars_new, r.bars_revised, r.bars_deleted) == (3, 0, 0)
    assert store.symbols() == ["ABC"]
    assert store.bars("ABC")["close"].tolist() == [10.5, 11.0, 11.2]


def test_reingesting_the_same_data_writes_nothing(store):
    store.ingest(symbol_data("ABC", bars_frame(BARS)), ingested_at=ts("2024-01-05"))
    r = store.ingest(symbol_data("ABC", bars_frame(BARS)), ingested_at=ts("2024-01-06"))
    assert not r.changed
    assert len(list((store.root / "bars" / "symbol=ABC").glob("*.parquet"))) == 1


def test_only_new_and_changed_rows_are_appended(store):
    store.ingest(symbol_data("ABC", bars_frame(BARS)), ingested_at=ts("2024-01-05"))
    revised = BARS[:2] + [("2024-01-04", 11, 11.5, 10.5, 11.25, 300), ("2024-01-05", 11.3, 11.4, 11, 11.1, 50)]
    r = store.ingest(symbol_data("ABC", bars_frame(revised)), ingested_at=ts("2024-01-06"))
    assert (r.bars_new, r.bars_revised) == (1, 1)
    latest_file = sorted((store.root / "bars" / "symbol=ABC").glob("*.parquet"))[-1]
    assert len(pd.read_parquet(latest_file)) == 2
    assert store.bars("ABC")["close"].tolist() == [10.5, 11.0, 11.25, 11.1]


def test_point_in_time_queries_see_the_data_as_it_was(store):
    store.ingest(symbol_data("ABC", bars_frame(BARS)), ingested_at=ts("2024-01-05"))
    revised = BARS[:2] + [("2024-01-04", 11, 11.5, 10.5, 99.0, 300)]
    store.ingest(symbol_data("ABC", bars_frame(revised)), ingested_at=ts("2024-02-01"))

    with Catalog(store.root) as cat:
        def close_on_4th(as_of):
            return cat.sql("SELECT close FROM bars_asof(?::TIMESTAMPTZ) WHERE date = '2024-01-04'",
                           [as_of])["close"].tolist()
        assert close_on_4th("2024-01-04 00:00:00+00") == []          # before the first ingest
        assert close_on_4th("2024-01-20 00:00:00+00") == [11.2]      # the original value
        assert close_on_4th("2024-02-02 00:00:00+00") == [99.0]      # after the revision
        assert cat.sql("SELECT close FROM bars WHERE date = '2024-01-04'")["close"].tolist() == [99.0]
        assert cat.sql("SELECT count(*) AS n FROM bars_history")["n"].item() == 4


def test_rows_missing_from_the_window_get_tombstones(store):
    store.ingest(symbol_data("ABC", bars_frame(BARS)), ingested_at=ts("2024-01-05"))
    without_3rd = [BARS[0], BARS[2]]
    r = store.ingest(symbol_data("ABC", bars_frame(without_3rd), start="2024-01-01", end="2024-01-04"),
                     ingested_at=ts("2024-01-06"))
    assert r.bars_deleted == 1
    assert store.bars("ABC")["date"].dt.strftime("%m-%d").tolist() == ["01-02", "01-04"]
    with Catalog(store.root) as cat:
        before = cat.sql("SELECT count(*) AS n FROM bars_asof('2024-01-05 18:00:00+00'::TIMESTAMPTZ)")["n"].item()
        assert before == 3


def test_rows_outside_the_requested_window_are_not_deleted(store):
    store.ingest(symbol_data("ABC", bars_frame(BARS)), ingested_at=ts("2024-01-05"))
    r = store.ingest(symbol_data("ABC", bars_frame(BARS[2:]), start="2024-01-04", end="2024-01-31"),
                     ingested_at=ts("2024-01-06"))
    assert not r.changed
    assert len(store.bars("ABC")) == 3


def test_a_deleted_row_that_comes_back_is_new_again(store):
    store.ingest(symbol_data("ABC", bars_frame(BARS)), ingested_at=ts("2024-01-05"))
    store.ingest(symbol_data("ABC", bars_frame(BARS[:2]), end="2024-01-04"), ingested_at=ts("2024-01-06"))
    r = store.ingest(symbol_data("ABC", bars_frame(BARS)), ingested_at=ts("2024-01-07"))
    assert r.bars_new == 1
    assert len(store.bars("ABC")) == 3


def test_actions_are_versioned_and_removed_actions_are_tombstoned(store):
    bars = bars_frame(BARS)
    store.ingest(symbol_data("ABC", bars, actions_frame([("2024-01-03", DIVIDEND, 0.25),
                                                         ("2024-01-04", SPLIT, 2.0)])),
                 ingested_at=ts("2024-01-05"))
    r = store.ingest(symbol_data("ABC", bars, actions_frame([("2024-01-03", DIVIDEND, 0.26)])),
                     ingested_at=ts("2024-01-06"))
    assert (r.actions_new, r.actions_revised, r.actions_deleted) == (0, 1, 1)
    actions = store.actions("ABC")
    assert actions[["kind", "value"]].values.tolist() == [[DIVIDEND, 0.26]]


def test_floating_point_noise_is_not_a_revision(store):
    store.ingest(symbol_data("ABC", bars_frame(BARS)), ingested_at=ts("2024-01-05"))
    noisy = [(d, o, h, l, c * (1 + 1e-12), v) for d, o, h, l, c, v in BARS]
    assert not store.ingest(symbol_data("ABC", bars_frame(noisy)), ingested_at=ts("2024-01-06")).changed


def test_ingest_times_stay_strictly_ordered_across_store_instances(tmp_path):
    first = ParquetStore(tmp_path)
    r1 = first.ingest(symbol_data("ABC", bars_frame(BARS)), ingested_at=ts("2024-01-05"))
    second = ParquetStore(tmp_path)
    r2 = second.ingest(symbol_data("XYZ", bars_frame(BARS)), ingested_at=ts("2024-01-01"))  # clock went back
    assert r2.ingested_at > r1.ingested_at


def test_every_ingest_is_logged(store):
    data = symbol_data("ABC", bars_frame(BARS))
    data.checks["vendor_adj_close_max_rel_error"] = 1e-7
    store.ingest(data, source="unit-test", ingested_at=ts("2024-01-05"))
    with Catalog(store.root) as cat:
        log = cat.sql(f"SELECT * FROM read_parquet('{(store.root / 'ingests').as_posix()}/*.parquet')")
    assert log["source"].item() == "unit-test"
    assert log["bars_new"].item() == 3
    assert "vendor_adj_close_max_rel_error" in log["checks"].item()


def test_symbols_with_unusual_characters(store):
    for symbol in ["BRK-B", "^GSPC", "RDS.A"]:
        store.ingest(symbol_data(symbol, bars_frame(BARS)))
    assert store.symbols() == sorted(["BRK-B", "^GSPC", "RDS.A"])
    with Catalog(store.root) as cat:
        assert sorted(cat.sql("SELECT DISTINCT symbol FROM bars")["symbol"]) == sorted(["BRK-B", "^GSPC", "RDS.A"])


def test_no_temporary_files_are_left_behind(store, source):
    store.ingest(source.fetch("AAA", "2020-01-01", "2020-12-31"))
    assert not list(store.root.rglob("*.tmp"))


@pytest.mark.parametrize("symbol", ["AAA", "BBB"])
def test_large_synthetic_history_round_trips(store, source, symbol):
    data = source.fetch(symbol, "2000-01-01", "2024-12-31")
    store.ingest(data)
    stored = store.bars(symbol)
    pd.testing.assert_series_equal(stored["close"], data.bars["close"], check_names=False)
    assert len(store.actions(symbol)) == len(data.actions)
