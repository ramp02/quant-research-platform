"""Out-of-sample predictions: a fresh model in every fold, scoring only rows it never trained on.

:func:`walk_forward` is how a model would really have been used. It retrains on the labels known
by the start of each block and predicts that block, including the last days whose labels are not
known yet (a live system trades on exactly those). :func:`cross_validate` scores every labelled row
with a model that never trained on it, under any splitter: purged k-fold, or shuffled k-fold to
measure the leak it causes.

Both return an :class:`Experiment`: the predictions, what each fold trained on, which inputs drove
the predictions, and the settings needed to reproduce the run. Its predictions plug straight into
the backtester as a signal.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..dataset import Dataset
from ..evaluate import daily_ic, newey_west_t
from .base import Model
from .cv import WalkForward, label_times
from .preprocess import Scaler, TrainingSet, cross_sectional_ranks, default_inputs, window_weights, zscores

#: How inputs and target are put on one scale. ``ranks``: across the symbols on each date (Stage 4's
#: daily stock panel). ``zscore``: each input standardised with the training rows' own mean and
#: standard deviation, refitted in every fold (order books, where ranks across a handful of symbols
#: mean little and the question is each symbol's own next move).
SCALES = ("ranks", "zscore")
TARGET_CLIP = 5.0


def _ns(values) -> np.ndarray:
    return pd.DatetimeIndex(values).as_unit("ns").to_numpy()


def _ns_index(frame: pd.DataFrame) -> pd.DataFrame:
    """The same frame with its dates at nanosecond resolution, so indexes from different sources
    (pandas 3 reads Parquet dates at microseconds) match exactly."""
    dates = pd.DatetimeIndex(frame.index.get_level_values("date")).as_unit("ns")
    index = pd.MultiIndex.from_arrays([dates, frame.index.get_level_values("symbol")], names=["date", "symbol"])
    return frame.set_axis(index)


class _Inputs:
    """The inputs of every row, and where each labelled row of the dataset sits among them."""

    def __init__(self, data: Dataset, features: pd.DataFrame | None, inputs: list[str] | None,
                 scale: str = "ranks"):
        if scale not in SCALES:
            raise ValueError(f"unknown scale {scale!r}: choose from {', '.join(SCALES)}")
        self.scale = scale
        raw = _ns_index(data.X if features is None else features)
        self.names = default_inputs(data.features) if inputs is None else [str(c) for c in inputs]
        missing = [c for c in self.names if c not in raw.columns]
        if missing:
            raise KeyError(f"inputs missing from the features: {', '.join(missing)}")
        if not self.names:
            raise ValueError("no model inputs")
        raw = raw[self.names].sort_index()
        self.raw = raw.astype(float)
        # ranks need no fitting, so they are computed once; z-scores are fitted in every fold
        self.ranks = cross_sectional_ranks(raw) if scale == "ranks" else None
        self.complete = raw.notna().all(axis=1).to_numpy()
        self.dates = _ns(raw.index.get_level_values("date"))
        self.frame = _ns_index(data.frame)
        self.rows = raw.index.get_indexer(self.frame.index)
        if (self.rows < 0).any():
            raise ValueError("the features frame lacks some of the dataset's rows")
        self.t0, self.t1 = label_times(self.frame["t1"])
        self.entry = _ns(self.frame["entry"])
        self.end = np.maximum(_ns(self.frame["end"]), self.t1) if "end" in self.frame else self.t1
        self.symbols = self.frame.index.get_level_values("symbol").to_numpy()
        # every session a label can start or end on, for counting overlaps
        self.calendar = np.unique(np.concatenate([self.dates, self.entry, self.t1, self.end]))

    def fold(self, rows: np.ndarray, weights: bool) -> tuple[TrainingSet, pd.DataFrame]:
        """The training set made of these labelled rows, and every row's inputs on the same scale
        (what the fold's model predicts from). Anything fitted is fitted on these rows alone."""
        frame = self.frame.iloc[rows]
        if self.scale == "ranks":
            context = self.ranks
            target = cross_sectional_ranks(frame[["label"]])["label"].to_numpy()   # ranked among these rows only
        else:
            context = zscores(self.raw, self.raw.iloc[self.rows[rows]])
            label = frame["label"].to_numpy(dtype=float)
            spread = label.std()
            target = (np.clip((label - label.mean()) / spread, -TARGET_CLIP, TARGET_CLIP) if spread > 0
                      else np.zeros(len(label)))
        if weights:
            w = window_weights(self.entry[rows], self.t1[rows], self.symbols[rows], self.calendar)
        else:
            w = np.ones(len(rows))
        return TrainingSet(context.iloc[self.rows[rows]], target, w, self.end[rows], context), context


@dataclass
class Experiment:
    predictions: pd.Series            # (date, symbol) -> score; higher means expected to do better
    folds: pd.DataFrame               # one row per fold: what it trained on and what it chose
    importance: pd.DataFrame          # fold x input: how much each input drove that fold's predictions
    info: dict = field(default_factory=dict)

    def signals(self) -> pd.DataFrame:
        """The predictions as a backtest signal named ``prediction``."""
        return self.predictions.to_frame("prediction")

    def daily_ic(self, labels: pd.Series) -> pd.Series:
        """Spearman correlation between the predictions and the labels on each date."""
        frame = pd.concat({"prediction": self.predictions, "label": _ns_index(labels.to_frame())["label"]},
                          axis=1, join="inner").dropna()
        return daily_ic(frame, ["prediction"], "label")["prediction"].dropna()

    def score(self, labels: pd.Series, horizon: int) -> dict:
        """Out-of-sample quality of the predictions against the realised labels: mean daily IC with
        its Newey-West t-statistic (``horizon - 1`` lags, as the labels overlap), how often the
        IC was positive, and the average label of the top quarter minus the bottom quarter."""
        ic = self.daily_ic(labels)
        frame = pd.concat({"prediction": self.predictions, "label": _ns_index(labels.to_frame())["label"]},
                          axis=1, join="inner").dropna()
        quantile = frame.groupby(level="date")["prediction"].rank(pct=True)
        spread = (frame["label"][quantile > 0.75].groupby(level="date").mean()
                  - frame["label"][quantile <= 0.25].groupby(level="date").mean())
        by_year = ic.groupby(ic.index.year).mean()
        return {
            "ic": float(ic.mean()), "ic_t": newey_west_t(ic, max(horizon - 1, 0)),
            "ic_positive_days": float((ic > 0).mean()), "ic_positive_years": float((by_year > 0).mean()),
            "quartile_spread": float(spread.mean()), "dates": int(len(ic)), "rows": int(len(frame)),
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.predictions.to_frame("prediction").to_parquet(path / "predictions.parquet")
        self.folds.to_parquet(path / "folds.parquet")
        self.importance.to_parquet(path / "importance.parquet")
        (path / "info.json").write_text(json.dumps(self.info, indent=2, default=str), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Experiment":
        path = Path(path)
        predictions = _ns_index(pd.read_parquet(path / "predictions.parquet"))["prediction"]
        return cls(predictions, pd.read_parquet(path / "folds.parquet"), pd.read_parquet(path / "importance.parquet"),
                   json.loads((path / "info.json").read_text(encoding="utf-8")))


def walk_forward(model: Model, data: Dataset, splitter: WalkForward | None = None, *,
                 features: pd.DataFrame | None = None, inputs: list[str] | None = None, stride: int = 1,
                 weights: bool = True, scale: str = "ranks") -> Experiment:
    """Retrain ``model`` on each block's known labels and predict the block.

    ``features`` is the full feature frame (``FeatureSet.compute``): every row with all inputs is
    predicted, including the last days that have no label yet. Without it, only the dataset's
    labelled rows are predicted. ``stride`` trains on every ``stride``-th date only: overlapping
    labels make neighbouring dates near-duplicates, so little is lost and fits are faster.
    ``scale`` says how inputs and target are scaled (see :data:`SCALES`).
    """
    splitter = splitter or WalkForward()
    if stride < 1:
        raise ValueError("stride must be at least 1")
    x = _Inputs(data, features, inputs, scale)
    predictable = np.flatnonzero(x.complete)
    on_stride = np.searchsorted(x.calendar, x.t0) % stride == 0
    folds, parts, importance = [], [], {}
    for k, (first, last) in enumerate(splitter.blocks(x.dates[predictable])):
        train = splitter.train_mask(x.t0, x.end, first, x.calendar) & on_stride
        when = x.dates[predictable]
        test = predictable[(when >= first) & (when <= last)]
        if not train.any() or not len(test):
            continue
        started = time.perf_counter()
        training, context = x.fold(np.flatnonzero(train), weights)
        fitted = model.clone().fit(training)
        X_test = context.iloc[test]
        parts.append(pd.Series(fitted.predict(X_test, context), index=X_test.index))
        seconds = time.perf_counter() - started
        explained = fitted.importance(X_test, context)
        if explained is not None:
            importance[k] = explained
        folds.append({
            "fold": k, "first": first, "last": last, "train_rows": int(train.sum()),
            "train_from": x.t0[train].min(), "train_to": x.t0[train].max(), "final_by": x.end[train].max(),
            "purged": int(((x.t0 < first) & (x.end >= first) & on_stride).sum()),
            "predicted": int(len(test)), "seconds": round(seconds, 3), **fitted.describe(),
        })
    if not parts:
        raise ValueError("no fold had both training rows and rows to predict: is the history long enough?")
    info = _info(model, data, x, splitter) | {"stride": stride, "weights": weights, "scale": scale}
    return _experiment(parts, folds, importance, info)


def cross_validate(model: Model, data: Dataset, splitter, *, features: pd.DataFrame | None = None,
                   inputs: list[str] | None = None, weights: bool = True, scale: str = "ranks") -> Experiment:
    """Every labelled row scored by a model that did not train on it, with any splitter
    (:class:`PurgedKFold`, :class:`ShuffledKFold`)."""
    x = _Inputs(data, features, inputs, scale)
    folds, parts, importance = [], [], {}
    for k, (train, test) in enumerate(splitter.split(x.frame["t1"])):
        started = time.perf_counter()
        training, context = x.fold(train, weights)
        fitted = model.clone().fit(training)
        X_test = context.iloc[x.rows[test]]
        parts.append(pd.Series(fitted.predict(X_test, context), index=X_test.index))
        explained = fitted.importance(X_test, context)
        if explained is not None:
            importance[k] = explained
        folds.append({
            "fold": k, "first": x.t0[test].min(), "last": x.t0[test].max(), "train_rows": int(len(train)),
            "dropped": int(len(x.t0) - len(train) - len(test)), "predicted": int(len(test)),
            "seconds": round(time.perf_counter() - started, 3), **fitted.describe(),
        })
    return _experiment(parts, folds, importance, _info(model, data, x, splitter) | {"scale": scale})


def fit_all(model: Model, data: Dataset, *, features: pd.DataFrame | None = None, inputs: list[str] | None = None,
            stride: int = 1, weights: bool = True) -> tuple[Model, Scaler, dict]:
    """``model`` fitted on every labelled row (every ``stride``-th date), with inputs and target
    z-scored as :func:`walk_forward` does with ``scale="zscore"``: the model a live system runs
    once the out-of-sample record has said it is worth running. Returns the fitted model, the
    :class:`Scaler` its inputs need, and the training details (the target's mean and standard
    deviation, the rows, the inputs)."""
    if stride < 1:
        raise ValueError("stride must be at least 1")
    x = _Inputs(data, features, inputs, "zscore")
    rows = np.flatnonzero(np.searchsorted(x.calendar, x.t0) % stride == 0)
    training, _ = x.fold(rows, weights)
    fitted = model.clone().fit(training)
    label = x.frame["label"].to_numpy(dtype=float)[rows]
    details = {"inputs": x.names, "rows": int(len(rows)), "stride": stride, "weights": weights,
               "target_mean": float(label.mean()), "target_std": float(label.std()), **fitted.describe()}
    return fitted, Scaler.fit(x.raw.iloc[x.rows[rows]]), details


def _info(model: Model, data: Dataset, x: _Inputs, splitter) -> dict:
    return {
        "model": model.name, "label": model.label, "params": model.params(), "inputs": x.names,
        "splitter": type(splitter).__name__,
        "splitter_params": asdict(splitter) if is_dataclass(splitter) else repr(splitter),
        "dataset": {k: data.info.get(k) for k in ("label_name", "label", "fingerprint", "feature_set", "benchmark",
                                                  "data_as_of", "start", "end")},
    }


def _experiment(parts: list[pd.Series], folds: list[dict], importance: dict, info: dict) -> Experiment:
    predictions = pd.concat(parts).sort_index().rename("prediction")
    table = pd.DataFrame(folds)
    for column in ("first", "last", "train_from", "train_to", "final_by"):
        if column in table:
            table[column] = pd.to_datetime(table[column])
    weights = pd.DataFrame(importance).T if importance else pd.DataFrame()
    dates = pd.DatetimeIndex(predictions.index.get_level_values("date"))
    daily = bool((dates == dates.normalize()).all())        # daily bars: dates; order books: times

    def when(value) -> str:
        return str(value.date()) if daily else value.isoformat()

    info = info | {"first_prediction": when(dates.min()), "last_prediction": when(dates.max()),
                   "predictions": int(len(predictions)), "folds": int(len(table))}
    return Experiment(predictions, table, weights, info)
