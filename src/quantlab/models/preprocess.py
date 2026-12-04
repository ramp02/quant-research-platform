"""What a model sees: cross-sectional ranks of the features, a ranked target, and sample weights.

Stage 2's features are in their own units (returns, volatilities, dollar volumes), and those units
drift with the market: a 40% volatility was calm in 2008 and wild in 2017. The models here predict
which stocks will do better than the others on a date, so each feature becomes its **rank across
the universe that day**, scaled to -1..1, as in Gu, Kelly and Xiu (2020). Ranking uses only that
date's values, so it needs no fitting and cannot leak. A missing value becomes 0, the middle.

The target is ranked the same way, but only among the rows of a training set. For labels whose
end varies (triple barrier), some of a date's labels can be known when a model is trained and
others not yet; ranking against the unknown ones would leak them. Sample weights (each label's
uniqueness, from Stage 2) are recomputed inside each training window for the same reason.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..labels import uniqueness

#: The same for every stock on a date, so they cannot rank stocks against each other.
CALENDAR = ("day_of_week", "month", "days_to_month_end")


def default_inputs(columns) -> list[str]:
    """Every per-stock feature. The ``_csr`` features are dropped too: once every feature is
    ranked across stocks, they duplicate their base feature exactly."""
    return [str(c) for c in columns if c not in CALENDAR and not str(c).endswith("_csr")]


def cross_sectional_ranks(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Each column's rank across the symbols on each date, from -1 (lowest) to 1 (highest).

    Ties share their average rank; a missing value, or a date with a single value, becomes 0.
    """
    data = frame[list(frame.columns) if columns is None else list(columns)].astype(float)
    ranks = data.groupby(level="date").rank(method="average")
    counts = data.notna().groupby(level="date").transform("sum").astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = 2 * (ranks - 1) / (counts - 1) - 1
    return scaled.where(counts > 1, 0.0).fillna(0.0)


@dataclass
class Scaler:
    """Standardises columns with a mean and standard deviation fitted once, then clips them to
    ``clip`` standard deviations. A missing value, or a column that was constant when fitted,
    becomes 0: the mean. A live trader saves the fitted values with its model, so a row is scaled
    exactly as the training rows were."""

    mean: pd.Series
    std: pd.Series                 # missing where the column was constant
    clip: float = 5.0

    @classmethod
    def fit(cls, rows: pd.DataFrame, clip: float = 5.0) -> "Scaler":
        std = rows.std(ddof=0)
        return cls(rows.mean(), std.where(std > 0), clip)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return ((frame - self.mean) / self.std).clip(-self.clip, self.clip).fillna(0.0)

    def transform_row(self, values: np.ndarray) -> np.ndarray:
        """One row, as a vector in the fitted columns' order: the same arithmetic as
        :meth:`transform`, without pandas, for the live trader."""
        scaled = (np.asarray(values, dtype=float) - self.mean.to_numpy()) / self.std.to_numpy()
        return np.nan_to_num(np.clip(scaled, -self.clip, self.clip), nan=0.0)


def zscores(frame: pd.DataFrame, fit: pd.DataFrame, clip: float = 5.0) -> pd.DataFrame:
    """Each column of ``frame`` standardised with the mean and standard deviation of ``fit`` (the
    training rows, so nothing about the rows being predicted leaks in) and clipped to ``clip``
    standard deviations. A missing value, or a column constant in ``fit``, becomes 0: the mean."""
    return Scaler.fit(fit, clip).transform(frame)


def window_weights(entry: np.ndarray, t1: np.ndarray, symbols: np.ndarray, calendar: np.ndarray) -> np.ndarray:
    """Each label's average uniqueness among the given labels of the same symbol, with bars
    counted on ``calendar`` (the sorted session dates): the weights a model trained on exactly
    these rows should use."""
    first = np.searchsorted(calendar, entry)
    last = np.searchsorted(calendar, t1)
    out = np.empty(len(entry))
    codes, _ = pd.factorize(symbols)
    for code in range(codes.max() + 1 if len(codes) else 0):
        rows = np.flatnonzero(codes == code)
        out[rows] = uniqueness(first[rows], last[rows], int(last[rows].max()) + 1)
    return out


@dataclass
class TrainingSet:
    """The rows one fold trains on, already transformed.

    ``X`` holds the model inputs indexed by ``(date, symbol)``; ``y`` the ranked target; ``end``
    when each label became final. ``context`` has the inputs of every row, labelled or not, for
    models that look back over a stock's recent history (it is causal: a row's inputs use only
    data up to its own date).
    """

    X: pd.DataFrame
    y: np.ndarray
    weight: np.ndarray
    end: np.ndarray
    context: pd.DataFrame | None = None

    def __len__(self) -> int:
        return len(self.X)

    @property
    def t0(self) -> np.ndarray:
        return pd.DatetimeIndex(self.X.index.get_level_values("date")).as_unit("ns").to_numpy()

    def take(self, rows: np.ndarray) -> "TrainingSet":
        rows = np.flatnonzero(rows) if rows.dtype == bool else rows
        return replace(self, X=self.X.iloc[rows], y=self.y[rows], weight=self.weight[rows], end=self.end[rows])

    def holdout(self, fraction: float) -> tuple["TrainingSet", "TrainingSet"]:
        """The last ``fraction`` of the dates for validation (early stopping), and for fitting the
        rows whose labels were final before the validation dates begin: purged, like the folds."""
        dates = np.unique(self.t0)
        first = dates[min(int(len(dates) * (1 - fraction)), len(dates) - 1)]
        return self.take(self.end < first), self.take(self.t0 >= first)
