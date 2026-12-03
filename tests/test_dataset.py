"""Training datasets: features at t joined to labels after t, weighted, saved with their provenance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlab import cli
from quantlab.dataset import LABEL_COLUMNS, Dataset, LeakError, build, check_no_leak
from quantlab.features import default_features
from quantlab.labels import LabelSpec, make_labels


@pytest.fixture(scope="module")
def built(synthetic_panel) -> Dataset:
    return build(synthetic_panel, default_features(), LabelSpec("demeaned", 10), benchmark="SPY")


def test_rows_join_features_at_t_to_labels_after_t(built, synthetic_panel, synthetic_features):
    frame = built.frame
    assert len(frame) > 9000 and not frame.isna().any().any()
    assert list(frame.columns) == built.features + LABEL_COLUMNS
    pd.testing.assert_frame_equal(frame[built.features], synthetic_features.loc[frame.index], check_exact=True)
    labels = make_labels(synthetic_panel, LabelSpec("demeaned", 10), benchmark="SPY").loc[frame.index]
    pd.testing.assert_frame_equal(frame[["label", "ret", "entry", "t1"]], labels[["label", "ret", "entry", "t1"]],
                                  check_exact=True)
    dates = frame.index.get_level_values("date").to_numpy()
    assert (frame["entry"].to_numpy() > dates).all() and (frame["t1"].to_numpy() > frame["entry"].to_numpy()).all()
    # the first rows are where the longest feature has just warmed up
    assert dates.min() == np.sort(synthetic_panel["date"].unique())[default_features().lookback - 1]


def test_weights_are_each_labels_uniqueness(built):
    w = built.weight
    assert ((w > 0) & (w <= 1)).all()
    assert w.median() == pytest.approx(1 / 10)


def test_build_restricts_decision_dates(synthetic_panel):
    ds = build(synthetic_panel, default_features(), LabelSpec("forward", 5), start="2004-01-01", end="2004-12-31")
    dates = ds.frame.index.get_level_values("date")
    assert dates.min() >= pd.Timestamp("2004-01-01") and dates.max() <= pd.Timestamp("2004-12-31")
    assert ds.info["start"].startswith("2004") and ds.info["label_name"] == "forward_5"
    assert ds.info["rows_dropped_warmup_or_unlabelled"] == 0
    assert ds.frame["t1"].max() > pd.Timestamp("2004-12-31")    # a December decision is known in January


def test_dataset_round_trips_through_parquet_with_its_provenance(built, tmp_path):
    path = built.save(tmp_path / "sets" / "demeaned.parquet")
    back = Dataset.load(path)
    pd.testing.assert_frame_equal(back.frame, built.frame, check_exact=True)
    assert back.features == built.features
    assert back.info["fingerprint"] == default_features().fingerprint
    assert back.info["label"] == {"kind": "demeaned", "horizon": 10, "upper": 1.0, "lower": 1.0, "vol_window": 21}
    assert back.info["universe"] == ["AAA", "BBB", "CCC", "DDD"]
    assert not list(tmp_path.glob("sets/*.tmp"))


def test_a_label_known_by_its_own_decision_date_is_refused(built):
    frame = built.frame.head(5).copy()
    frame.iloc[2, frame.columns.get_loc("t1")] = frame.index[2][0]
    with pytest.raises(LeakError, match="known"):
        check_no_leak(frame)
    frame = built.frame.head(5).copy()
    frame.iloc[1, frame.columns.get_loc("entry")] = frame.index[1][0]
    with pytest.raises(LeakError, match="enters"):
        check_no_leak(frame)


def test_features_commands(tmp_path, capsys):
    data = str(tmp_path / "store")
    symbols = ["AAA", "BBB", "CCC", "DDD", "EEE", "SPY"]
    assert cli.main(["--data", data, "fetch", *symbols, "--source", "synthetic",
                     "--start", "2003-01-01", "--end", "2006-12-31"]) == 0
    assert cli.main(["--data", data, "features", "list"]) == 0
    ic_csv = tmp_path / "ic.csv"
    assert cli.main(["--data", data, "features", "ic", "--horizon", "5", "--csv", str(ic_csv)]) == 0
    assert cli.main(["--data", data, "features", "build", "--label", "triple_barrier", "--horizon", "10"]) == 0
    assert cli.main(["--data", data, "features", "audit", "--cuts", "2", "--samples", "2"]) == 0
    plain = tmp_path / "plain.parquet"
    assert cli.main(["--data", data, "features", "build", "--benchmark", "none", "--out", str(plain)]) == 0
    assert cli.main(["--data", data, "features", "ic", "--benchmark", "QQQ"]) == 1
    assert cli.main(["--data", data, "features", "ic", "--as-of", "2020-01-01"]) == 1   # nothing known yet
    out = capsys.readouterr().out
    assert "fingerprint" in out and ", 0 changed" in out and "label demeaned_5" in out
    assert len(list((tmp_path / "store" / "datasets").glob("triple_barrier_10_1_1_21-*.parquet"))) == 1
    assert pd.read_csv(ic_csv)["feature"].nunique() == 39
    saved = Dataset.load(plain)
    assert "beta_63" not in saved.features and "ret_5_csr" in saved.features
    assert pd.Timestamp(saved.info["data_as_of"]).tz is not None
