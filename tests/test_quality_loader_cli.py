import logging

import pandas as pd
import pytest

from quantlab import cli
from quantlab.data import quality
from quantlab.data.catalog import Catalog
from quantlab.data.loader import Loader, last_completed_session
from quantlab.data.schema import DIVIDEND, SPLIT, SymbolData

from conftest import actions_frame, bars_frame, symbol_data

# ------------------------------------------------------------------ quality


def flat(dates, price=100.0, volume=1000):
    return [(d, price, price, price, price, volume) for d in dates]


def checks_found(store, **kwargs):
    with Catalog(store.root, corrections=None) as cat:
        issues = quality.report(cat, **kwargs)
    return issues


def test_clean_synthetic_data_passes_every_check(store, source):
    for symbol in ["AAA", "BBB", "CCC"]:
        store.ingest(source.fetch(symbol, "2015-01-01", "2024-12-31"))
    assert checks_found(store).empty


def test_each_check_finds_its_problem(store):
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-01", periods=12)]
    good = flat(days)
    for symbol in ["G1", "G2"]:
        store.ingest(symbol_data(symbol, bars_frame(good)))

    bad = flat(days)
    bad[1] = (days[1], 100, 99, 98, 100, 1000)           # high below open/close
    bad[2] = (days[2], 100, 100, 0, 100, 1000)           # zero low
    bad[3] = (days[3], 100, 100, 100, 100, -5)           # negative volume
    bad[4] = (days[4], 160, 160, 160, 160, 1000)         # +60% jump...
    bad[5] = (days[5], 100, 100, 100, 100, 1000)         # ...and back
    del bad[7]                                           # missing session
    for i in range(7, 11):                               # stale: same close, no volume
        bad[i] = (bad[i][0], 100, 100, 100, 100, 0)
    actions = actions_frame([(days[9], DIVIDEND, 0.5), (days[10], DIVIDEND, 0.5),   # duplicate
                             (days[8], DIVIDEND, 150.0),                           # exceeds price
                             ("2024-01-06", SPLIT, 1.0)])                          # Saturday
    store.ingest(symbol_data("BAD", bars_frame(bad), actions))

    issues = checks_found(store, stale_days=3)
    found = set(issues[issues["symbol"] == "BAD"]["check"])
    assert found == {"ohlc_inconsistent", "non_positive_price", "negative_volume", "unexplained_jump",
                     "missing_session", "stale_price", "duplicate_dividend", "dividend_exceeds_price",
                     "action_on_closed_day"}
    assert set(issues["symbol"]) == {"BAD"}
    assert not quality.summary(issues).empty


def test_corrections_clear_the_problem_they_fix(store, tmp_path):
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-01", periods=5)]
    store.ingest(symbol_data("X", bars_frame(flat(days)),
                             actions_frame([(days[2], DIVIDEND, 0.5), (days[3], DIVIDEND, 0.5)])))
    fixes = tmp_path / "fixes.csv"
    fixes.write_text(f"symbol,date,kind,value,reason\nX,{days[3]},dividend,,duplicate\n")
    with Catalog(store.root, corrections=None) as cat:
        assert "duplicate_dividend" in set(quality.report(cat)["check"])
    with Catalog(store.root, corrections=fixes) as cat:
        assert quality.report(cat).empty


# ------------------------------------------------------------------ loader


def test_incremental_updates_equal_one_full_download(tmp_path, source):
    from quantlab.data.store import ParquetStore

    stepwise = Loader(ParquetStore(tmp_path / "a"), source, default_start="2010-01-01")
    stepwise.update(["AAA"], end="2015-06-30")
    stepwise.update(["AAA"], end="2019-12-31")
    stepwise.update(["AAA"], end="2024-12-31")
    once = Loader(ParquetStore(tmp_path / "b"), source)
    once.fetch(["AAA"], "2010-01-01", "2024-12-31")

    a, b = stepwise.store.bars("AAA"), once.store.bars("AAA")
    pd.testing.assert_frame_equal(a.drop(columns="ingested_at"), b.drop(columns="ingested_at"))
    pd.testing.assert_frame_equal(stepwise.store.actions("AAA").drop(columns="ingested_at"),
                                  once.store.actions("AAA").drop(columns="ingested_at"))


def test_update_refetches_an_overlap_and_records_revisions(store):
    class RevisingSource:
        name = "revising"

        def __init__(self):
            self.close = 10.0
            self.requests = []

        def fetch(self, symbol, start, end):
            self.requests.append((start, end))
            days = pd.bdate_range(max(start, pd.Timestamp("2024-01-01")), end)
            rows = [(d, 10, 10, 10, self.close if d == days[-1] else 10.0, 1) for d in days]
            return SymbolData(symbol, start, end, bars_frame(rows), actions_frame([]))

    src = RevisingSource()
    loader = Loader(store, src, default_start="2024-01-01", overlap_days=7)
    loader.update(["X"], end="2024-01-31")
    src.close = 10.5                                     # vendor corrects the last bar
    result = loader.update(["X"], end="2024-01-31")[0]
    assert result.bars_revised == 1
    assert src.requests[1][0] == pd.Timestamp("2024-01-24")  # last stored date minus the overlap


def test_loader_warns_when_vendor_adjustment_disagrees(store, caplog):
    class Disagreeing:
        name = "disagreeing"

        def fetch(self, symbol, start, end):
            data = SymbolData(symbol, start, end, bars_frame(flat(["2024-01-02"])), actions_frame([]))
            data.checks["vendor_adj_close_max_rel_error"] = 0.05
            return data

    with caplog.at_level(logging.WARNING):
        Loader(store, Disagreeing()).fetch(["X"], "2024-01-01", "2024-01-05")
    assert "differs" in caplog.text


@pytest.mark.parametrize("utc, expected", [
    ("2026-12-03 14:00", "2026-12-02"),   # 09:00 New York: market not open yet
    ("2026-12-03 20:00", "2026-12-02"),   # 15:00: trading, today's bar is partial
    ("2026-12-03 21:45", "2026-12-03"),   # 16:45: closed and settled
    ("2026-07-01 20:45", "2026-07-01"),   # 16:45 in summer time
])
def test_last_completed_session(utc, expected):
    assert last_completed_session(pd.Timestamp(utc, tz="UTC")) == pd.Timestamp(expected)


# ------------------------------------------------------------------ CLI


def test_cli_end_to_end_with_synthetic_data(tmp_path, capsys):
    data = str(tmp_path / "store")
    assert cli.main(["--data", data, "fetch", "AAA", "BBB", "CCC", "--source", "synthetic",
                     "--start", "2020-01-01", "--end", "2024-12-31"]) == 0
    assert cli.main(["--data", data, "update", "--source", "synthetic"]) == 0
    assert cli.main(["--data", data, "info"]) == 0
    assert cli.main(["--data", data, "quality"]) == 0
    assert cli.main(["--data", data, "sql", "SELECT symbol, count(*) AS n FROM bars GROUP BY 1 ORDER BY 1"]) == 0
    out = capsys.readouterr().out
    assert "No data-quality issues found." in out
    assert "AAA" in out and "CCC" in out
