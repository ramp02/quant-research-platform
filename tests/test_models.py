"""Stage 4: cross-validation that respects overlapping labels, models, and the experiment runner."""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

from conftest import gbm_panel
from quantlab import cli
from quantlab.backtest import Backtest, CostModel, RankStrategy
from quantlab.dataset import Dataset, build
from quantlab.features import default_features
from quantlab.labels import LabelSpec, uniqueness
from quantlab.models import (LSTM, MLP, Experiment, FeatureModel, LightGBM, Model, PurgedKFold, Ridge, ShuffledKFold,
                             TrainingSet, WalkForward, cross_sectional_ranks, cross_validate, default_inputs,
                             walk_forward)
from quantlab.models.cv import label_times
from quantlab.models.neural import Sequences
from quantlab.models.preprocess import window_weights

FEATURES = default_features()


@pytest.fixture(scope="module")
def walk():
    """Random walks: features, the full feature frame and 21-day market-neutral labels."""
    panel = gbm_panel(10, 1100, seed=7)
    features = FEATURES.compute(panel, benchmark="SPY")
    data = build(panel, FEATURES, LabelSpec("demeaned", 21), benchmark="SPY", features=features)
    return panel, features, data


def planted(signal, symbols: int = 20, dates: int = 500, inputs: int = 5, horizon: int = 1, noise: float = 1.0,
            seed: int = 0) -> Dataset:
    """A dataset built directly: independent normal inputs ``x0..``, and a label that is
    ``signal(X)`` plus noise, known ``horizon`` sessions after entry."""
    rng = np.random.default_rng(seed)
    calendar = pd.bdate_range("2010-01-04", periods=dates + horizon + 1)
    index = pd.MultiIndex.from_product([calendar[:dates], [f"S{i:02d}" for i in range(symbols)]],
                                       names=["date", "symbol"])
    X = pd.DataFrame(rng.standard_normal((len(index), inputs)), index=index, columns=[f"x{i}" for i in range(inputs)])
    position = np.repeat(np.arange(dates), symbols)
    label = signal(X) + noise * rng.standard_normal(len(X))
    frame = X.assign(label=label, ret=label, entry=calendar[position + 1], t1=calendar[position + 1 + horizon],
                     end=calendar[position + 1 + horizon], weight=1.0)
    return Dataset(frame, list(X.columns), {"label_name": "planted"})


class Spy(Model):
    """Records what each fold trained on; predicts zeros."""

    name = "spy"

    def __init__(self, seen: list | None = None):
        self.seen = [] if seen is None else seen

    def params(self) -> dict:
        return {"seen": self.seen}

    def fit(self, data: TrainingSet) -> "Spy":
        self.seen.append(data)
        return self

    def predict(self, X, context=None):
        return np.zeros(len(X))


def ic_of(experiment: Experiment, data: Dataset, horizon: int = 21) -> dict:
    return experiment.score(data.frame["label"], horizon)


# ------------------------------------------------------------------ splitters


def test_purged_k_fold_never_trains_on_a_label_that_touches_the_test_period(walk):
    _, _, data = walk
    t0, t1 = label_times(data.t1)
    dates = np.unique(t0)
    tested = np.zeros(len(t0), dtype=int)
    for train, test in PurgedKFold(5, embargo=10).split(data.t1):
        tested[test] += 1
        assert not np.intersect1d(train, test).size
        first, last = t0[test].min(), t0[test].max()
        assert set(np.unique(t0[test])) == set(dates[(dates >= first) & (dates <= last)])   # whole dates
        horizon = t1[test].max()
        assert not ((t0[train] <= horizon) & (t1[train] >= first)).any()
        embargoed = dates[dates > horizon][:10]
        if len(embargoed):
            assert not ((t0[train] > horizon) & (t0[train] <= embargoed[-1])).any()
            assert (t0[train] > embargoed[-1]).any() or first == dates[0] or horizon >= dates[-1]
    assert (tested == 1).all()                                  # every row is tested exactly once

    # without purging the same folds do train on overlapping labels: the check above has teeth
    train, test = next(iter(PurgedKFold(5, purge=False).split(data.t1)))
    assert ((t0[train] <= t1[test].max()) & (t1[train] >= t0[test].min())).any()


def test_walk_forward_trains_only_on_labels_known_before_each_block(walk):
    _, features, data = walk
    seen: list[TrainingSet] = []
    experiment = walk_forward(Spy(seen), data, WalkForward(every=63, min_train=252, window=400), features=features)
    calendar = np.unique(pd.DatetimeIndex(features.dropna().index.get_level_values("date")).as_unit("ns"))
    folds = experiment.folds
    assert len(seen) == len(folds) > 5
    for fold, train in zip(folds.itertuples(), seen):
        first = np.datetime64(fold.first, "ns")
        assert (train.end < first).all()                        # every label final before the block
        start = calendar[max(int(np.searchsorted(calendar, first)) - 400, 0)]
        assert (train.t0 >= start).all()                        # the rolling window
    # blocks tile the predictions: each row once, from min_train sessions in, up to the last day
    predicted = experiment.predictions.index
    assert not predicted.duplicated().any()
    assert predicted.get_level_values("date").min() == pd.Timestamp(calendar[252])
    assert predicted.get_level_values("date").max() == features.index.get_level_values("date").max()
    assert (folds["purged"] > 0).all()                        # labels still open at each retrain are left out


def test_shuffled_k_fold_finds_a_signal_in_noise_and_purging_removes_it(walk):
    """The leak the purged splitters exist for. On random walks nothing is predictable, but with
    overlapping labels a row's neighbours in time carry most of its label, and trees can find
    them: shuffled k-fold scores well out of sample. Purged k-fold and walk-forward do not."""
    _, features, data = walk
    memoriser = LightGBM(trees=150, leaves=31, min_leaf=20, patience=0)   # free to memorise
    shuffled = ic_of(cross_validate(memoriser, data, ShuffledKFold(5), features=features), data)
    purged = ic_of(cross_validate(memoriser, data, PurgedKFold(5, embargo=21), features=features), data)
    forward = ic_of(walk_forward(memoriser, data, WalkForward(every=126, min_train=252), features=features), data)
    assert shuffled["ic"] > 0.4 and shuffled["ic_t"] > 10
    assert abs(purged["ic"]) < 0.2 and abs(forward["ic"]) < 0.2                   # noise: about 0.06 either way


# ------------------------------------------------------------------ inputs and weights


def test_cross_sectional_ranks_use_only_the_same_date():
    index = pd.MultiIndex.from_product([pd.bdate_range("2020-01-01", periods=3), ["A", "B", "C", "D"]],
                                       names=["date", "symbol"])
    frame = pd.DataFrame({"f": [1.0, 2.0, 3.0, 4.0, 5.0, 5.0, np.nan, 1.0, 7.0, np.nan, np.nan, np.nan]}, index=index)
    ranks = cross_sectional_ranks(frame)["f"].to_numpy()
    assert np.allclose(ranks[:4], [-1, -1 / 3, 1 / 3, 1])
    assert ranks[4:8].tolist() == [0.5, 0.5, 0.0, -1.0]       # ties share a rank; missing is the middle
    assert ranks[8:].tolist() == [0.0] * 4                     # one value on a date says nothing
    changed = frame.copy()
    changed.iloc[4:] = [[100.0], [-3.0], [np.nan], [8.0], [1.0], [2.0], [3.0], [4.0]]
    assert np.array_equal(cross_sectional_ranks(changed)["f"].to_numpy()[:4], ranks[:4])
    monotone = frame.assign(f=np.exp(frame["f"]))
    assert np.allclose(cross_sectional_ranks(monotone)["f"], ranks)
    assert default_inputs(["ret_5", "ret_5_csr", "month", "vol_63"]) == ["ret_5", "vol_63"]


def test_window_weights_are_uniqueness_among_the_given_labels_only():
    calendar = pd.bdate_range("2020-01-01", periods=10).as_unit("ns").to_numpy()
    entry = calendar[[0, 1, 0]]
    t1 = calendar[[3, 4, 3]]
    symbols = np.array(["A", "A", "B"])
    w = window_weights(entry, t1, symbols, calendar)
    # A's labels cover bars 1-3 and 2-4: concurrency 1, 2, 2, 1; B's single label overlaps nothing
    assert np.allclose(w, [2 / 3, 2 / 3, 1.0])
    assert np.allclose(window_weights(entry[:1], t1[:1], symbols[:1], calendar), [1.0])
    assert np.allclose(w[:2], uniqueness(np.array([0, 1]), np.array([3, 4]), 5))


def test_the_holdout_for_early_stopping_is_purged():
    data = planted(lambda X: 0 * X["x0"], dates=100, horizon=5)
    inputs = TrainingSet(data.X, data.y.to_numpy(), np.ones(len(data)), label_times(data.t1)[1])
    fit, valid = inputs.holdout(0.2)
    first = valid.t0.min()
    assert len(np.unique(valid.t0)) == 20 and (fit.end < first).all()
    assert len(fit) + len(valid) < len(inputs)                 # the overlapping labels in between are dropped


def test_sequence_windows_hold_only_the_stocks_own_past():
    index = pd.MultiIndex.from_product([pd.bdate_range("2020-01-01", periods=6), ["A", "B"]], names=["date", "symbol"])
    context = pd.DataFrame({"x": np.arange(12.0)}, index=index)           # A: 0, 2, 4, ...; B: 1, 3, 5, ...
    sequences = Sequences(context, lookback=3)
    rows = sequences.positions(context.index)
    windows = sequences.windows(rows)[:, :, 0]
    assert windows[0].tolist() == [0, 0, 0]                    # A's first day: nothing before it
    assert windows[2].tolist() == [0, 0, 2]
    assert windows[10].tolist() == [6, 8, 10]                  # A on day 6: days 4 to 6, oldest first
    assert windows[11].tolist() == [7, 9, 11]                  # B never sees A
    assert (windows <= np.arange(12)[:, None]).all()


# ------------------------------------------------------------------ models


def test_ridge_is_weighted_least_squares():
    rng = np.random.default_rng(3)
    index = pd.MultiIndex.from_product([pd.bdate_range("2020-01-01", periods=40), list("ABCDE")],
                                       names=["date", "symbol"])
    X = pd.DataFrame(rng.standard_normal((200, 3)), index=index, columns=["a", "b", "c"])
    y = X.to_numpy() @ [0.5, -1.0, 0.0] + 0.3 + 0.1 * rng.standard_normal(200)
    t1 = np.zeros(200, dtype="datetime64[ns]")
    fitted = Ridge(alpha=0.0).fit(TrainingSet(X, y, np.ones(200), t1))
    design = np.column_stack([np.ones(200), X.to_numpy()])
    expected = np.linalg.lstsq(design, y, rcond=None)[0]
    assert np.allclose([fitted.intercept, *fitted.coef], expected)
    # a weight of 2 is the same as the row appearing twice
    w = np.where(np.arange(200) < 50, 2.0, 1.0)
    weighted = Ridge(alpha=0.1).fit(TrainingSet(X, y, w, t1))
    doubled = Ridge(alpha=0.1).fit(TrainingSet(pd.concat([X, X.iloc[:50]]), np.r_[y, y[:50]], np.ones(250),
                                               np.r_[t1, t1[:50]]))
    assert np.allclose(weighted.coef, doubled.coef) and np.isclose(weighted.intercept, doubled.intercept)
    assert np.abs(Ridge(alpha=1e6).fit(TrainingSet(X, y, np.ones(200), t1)).coef).max() < 1e-4


def test_models_recover_a_planted_signal():
    """A linear part every model can see, and an interaction only a nonlinear model can."""
    data = planted(lambda X: 0.4 * X["x0"] + 0.8 * X["x1"] * X["x2"], noise=0.8)
    splitter = WalkForward(every=100, min_train=200)
    scores = {name: ic_of(walk_forward(model, data, splitter), data, 1)["ic"] for name, model in [
        ("baseline", FeatureModel("x0")), ("ridge", Ridge()), ("lightgbm", LightGBM(min_leaf=50)),
        ("mlp", MLP(epochs=30))]}
    assert 0.15 < scores["baseline"] < 0.35 and 0.15 < scores["ridge"] < 0.35      # the linear part only
    assert scores["lightgbm"] > scores["ridge"] + 0.1 and scores["mlp"] > scores["ridge"] + 0.1


def test_the_lstm_reads_each_stocks_past_and_nothing_else():
    """The label is an input's value three days earlier: invisible to a model of today's inputs,
    plain to one that reads the stock's recent history."""
    def lagged(X: pd.DataFrame) -> pd.Series:
        return X["x0"].groupby(level="symbol").shift(3).fillna(0.0)

    data = planted(lagged, symbols=12, dates=400, inputs=2, noise=0.3)
    splitter = WalkForward(every=100, min_train=200)
    def lstm(lookback: int) -> LSTM:
        return LSTM(lookback=lookback, hidden=16, epochs=20, batch=128, lr=3e-3, valid=0)

    sees = ic_of(walk_forward(lstm(5), data, splitter), data, 1)
    short = ic_of(walk_forward(lstm(3), data, splitter), data, 1)
    mlp = ic_of(walk_forward(MLP(epochs=10), data, splitter), data, 1)
    assert sees["ic"] > 0.6
    assert abs(short["ic"]) < 0.1 and abs(mlp["ic"]) < 0.1      # three days back is out of reach of both


@pytest.mark.parametrize("model", [Ridge(), LightGBM(trees=100, min_leaf=50), MLP(epochs=4),
                                   LSTM(lookback=5, epochs=2, valid=0)], ids=lambda m: m.name)
def test_predictions_before_a_cut_do_not_change_when_the_future_is_removed(model):
    """The truncation audit of Stage 2, for a whole walk-forward run. Cut the prices at a date,
    rebuild features and labels, retrain every fold: every prediction up to the cut must be
    identical, bit for bit.

    Two things make it strict. Triple-barrier labels are often known before their horizon ends.
    And one stock stops trading for ten sessions around a retrain, so its labels from the same
    days end later than the others': at that retrain a date is partly final and partly not, and
    anything computed from labels that were not final yet (target ranks, sample weights) changes
    when the future is cut off."""
    panel = gbm_panel(8, 900, seed=11)
    label = LabelSpec("triple_barrier", horizon=10)
    splitter = WalkForward(every=63, min_train=189)
    complete = FEATURES.compute(panel, benchmark="SPY").dropna().index.get_level_values("date")
    sessions = pd.DatetimeIndex(sorted(panel["date"].unique()))
    i = sessions.get_loc(pd.Timestamp(splitter.blocks(complete)[3][0]))
    panel = panel[~((panel["symbol"] == "S00") & panel["date"].between(sessions[i - 6], sessions[i + 3]))]

    def run(prices):
        features = FEATURES.compute(prices, benchmark="SPY")
        data = build(prices, FEATURES, label, benchmark="SPY", features=features)
        return walk_forward(model, data, splitter, features=features)

    full = run(panel)
    assert full.folds["first"].iloc[3] == sessions[i]
    cut = sessions[i + 4]                                       # just after that retrain
    short = run(panel[panel["date"] <= cut])
    before = full.predictions[full.predictions.index.get_level_values("date") <= cut]
    assert len(before) > 1000 and before.index.equals(short.predictions.index)
    assert np.array_equal(before.to_numpy(), short.predictions.to_numpy())


# ------------------------------------------------------------------ experiments, tracking and the CLI


def test_experiment_round_trip_and_backtest(walk, tmp_path):
    panel, features, data = walk
    experiment = walk_forward(LightGBM(trees=50), data, WalkForward(every=126, min_train=252), features=features)
    assert experiment.predictions.index.get_level_values("date").max() > data.frame.index.get_level_values("date").max()
    assert set(experiment.importance.columns) == set(default_inputs(data.features))
    loaded = Experiment.load(experiment.save(tmp_path / "run"))
    assert loaded.predictions.equals(experiment.predictions) and loaded.info == experiment.info
    assert loaded.folds.drop(columns="seconds").equals(experiment.folds.drop(columns="seconds"))

    start = experiment.info["first_prediction"]
    result = Backtest(panel, RankStrategy("prediction", top=3, bottom=3, every=21), signals=experiment.signals(),
                      start=start, costs=CostModel.free(), benchmark=None).run()
    assert result.orders["decided"].min() == pd.Timestamp(start) and len(result.trades) > 50


def test_tracker_records_every_trial(tmp_path):
    pytest.importorskip("mlflow")
    from quantlab.models.tracking import Tracker

    tracker = Tracker(tmp_path / "mlflow", "test")
    predictions = pd.Series([0.1, -0.2], index=pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2020-01-02"), "A"), (pd.Timestamp("2020-01-02"), "B")], names=["date", "symbol"]))
    ids = [tracker.log(f"model {i}", {"model": "ridge", "walk_forward": {"every": 21}, "inputs": ["a", "b"]},
                       {"sharpe": 0.5 * i, "ic": 0.01 * i, "nothing": float("nan")},
                       tables={"predictions": predictions.rename("prediction")}) for i in range(3)]
    runs = Tracker(tmp_path / "mlflow", "test").runs()                # a new tracker sees the same store
    assert sorted(runs["run_id"]) == sorted(ids) and "nothing" not in runs
    assert runs.loc[runs["run"] == "model 2", "params.walk_forward.every"].item() == "21"
    assert sorted(tracker.trial_sharpes()) == pytest.approx([0.0, 0.5 / 252 ** 0.5, 1.0 / 252 ** 0.5])
    assert tracker.artifact(ids[1], "predictions")["prediction"].tolist() == [0.1, -0.2]


def test_model_commands(tmp_path, capsys):
    data = str(tmp_path / "store")
    assert cli.main(["--data", data, "fetch", "AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "SPY", "--source",
                     "synthetic", "--start", "2001-01-01", "--end", "2005-12-31"]) == 0
    common = ["--every", "126", "--min-train", "252", "--top", "2"]
    assert cli.main(["--data", data, "model", "train", "ridge", *common, "--no-track",
                     "--save", str(tmp_path / "ridge")]) == 0
    assert cli.main(["--data", data, "model", "validate", "momentum", *common, "--bottom", "2", "--folds", "3"]) == 0
    assert cli.main(["--data", data, "model", "train", "ridge", "--benchmark", "QQQ"]) == 1
    out = capsys.readouterr().out
    assert "Information coefficient" in out and "walk-forward" in out and "shuffled k-fold" in out
    assert Experiment.load(tmp_path / "ridge").info["model"] == "ridge"
    if importlib.util.find_spec("mlflow"):
        assert cli.main(["--data", data, "model", "train", "lightgbm", *common, "--experiment", "t"]) == 0
        assert cli.main(["--data", data, "model", "train", "momentum", *common, "--experiment", "t"]) == 0
        assert cli.main(["--data", data, "model", "runs", "--experiment", "t"]) == 0
        out = capsys.readouterr().out
        assert "counting all 2 runs" in out and "2 trials" in out


def test_bad_settings_fail_loudly(walk):
    _, features, data = walk
    with pytest.raises(ValueError):
        PurgedKFold(1)
    with pytest.raises(ValueError):
        PurgedKFold(3, embargo=5, purge=False)
    with pytest.raises(ValueError):
        WalkForward(every=0)
    with pytest.raises(ValueError):
        walk_forward(Ridge(), data, WalkForward(min_train=10_000), features=features)
    with pytest.raises(KeyError):
        walk_forward(Ridge(), data, inputs=["not_a_feature"], features=features)
    with pytest.raises(ValueError):
        label_times(pd.Series(data.frame.index.get_level_values("date"), index=data.frame.index))  # t1 == t0
    with pytest.raises(ValueError):
        LSTM().predict(data.X.iloc[:5], None)                  # an LSTM needs each stock's history
