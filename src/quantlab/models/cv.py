"""Cross-validation for overlapping labels: purged k-fold and walk-forward.

Ordinary k-fold assumes rows are independent, and financial rows are not. A 21-day return labelled
today shares 20 of its days with tomorrow's, so a model tested on today but trained on tomorrow
has already seen most of the answer. On random walks, where nothing can be predicted, that alone
gives a model a convincing out-of-sample score (the tests show it). The remedies, after Lopez de
Prado (Advances in Financial Machine Learning, chapter 7):

* **folds by date, not by row:** every stock on a date shares that day's market move, so a date is
  never split between training and testing;
* **purging:** a training row whose label interval ``[t0, t1]`` touches the test period, from the
  first test date to the last test label's ``t1``, is dropped. The intervals are closed, so a label
  that ends on the first test day is dropped too;
* **embargo:** training rows that start within ``embargo`` sessions after the test period are
  dropped as well, because their features are built from returns inside it;
* **walk-forward:** train only on labels known before the first test date, test on the next block,
  retrain, repeat. It is the only scheme that matches how a model is used, so it is the one the
  platform reports; purged k-fold is for model selection inside a training window.

Splitters take ``t1``, a Series of label end dates indexed by ``(date, symbol)`` (``Dataset.t1``),
and yield ``(train, test)`` arrays of row positions, like scikit-learn's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

Split = tuple[np.ndarray, np.ndarray]


def label_times(t1: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Decision dates ``t0`` and label end dates ``t1``, as ``datetime64[ns]`` arrays."""
    if "date" not in (t1.index.names or []):
        raise ValueError("t1 must be indexed by (date, symbol)")
    t0 = pd.DatetimeIndex(t1.index.get_level_values("date")).as_unit("ns").to_numpy()
    end = pd.DatetimeIndex(t1.to_numpy()).as_unit("ns").to_numpy()
    if np.isnat(end).any():
        raise ValueError("every row needs the date its label is known (t1)")
    if not (end > t0).all():
        raise ValueError("a label must end after its decision date")
    return t0, end


def overlaps(t0: np.ndarray, t1: np.ndarray, start, end) -> np.ndarray:
    """Rows whose label interval ``[t0, t1]`` touches ``[start, end]`` (both closed)."""
    return (t0 <= end) & (t1 >= start)


def _date(value) -> np.datetime64:
    return np.datetime64(pd.Timestamp(value).as_unit("ns").to_datetime64(), "ns")


@dataclass(frozen=True)
class PurgedKFold:
    """K contiguous blocks of dates; each is the test set once, with the rest (purged and
    embargoed) for training. ``purge=False`` with no embargo is plain k-fold by date."""

    n_splits: int = 5
    embargo: int = 0
    purge: bool = True

    def __post_init__(self) -> None:
        if self.n_splits < 2:
            raise ValueError("need at least two folds")
        if self.embargo < 0:
            raise ValueError("the embargo cannot be negative")
        if self.embargo and not self.purge:
            raise ValueError("an embargo only makes sense with purging")

    def get_n_splits(self, *_args, **_kwargs) -> int:
        return self.n_splits

    def split(self, t1: pd.Series) -> Iterator[Split]:
        t0, end = label_times(t1)
        dates = np.unique(t0)
        if len(dates) < self.n_splits:
            raise ValueError(f"{len(dates)} dates cannot make {self.n_splits} folds")
        for block in np.array_split(dates, self.n_splits):
            first, last = block[0], block[-1]
            test = (t0 >= first) & (t0 <= last)
            train = ~test
            if self.purge:
                horizon = end[test].max()                      # the test labels' information ends here
                train &= ~overlaps(t0, end, first, horizon)
                if self.embargo:
                    after = dates[dates > horizon][:self.embargo]
                    if len(after):
                        train &= ~((t0 > horizon) & (t0 <= after[-1]))
            yield np.flatnonzero(train), np.flatnonzero(test)


@dataclass(frozen=True)
class ShuffledKFold:
    """Textbook k-fold: rows shuffled into folds and nothing purged. It leaks whenever labels
    overlap, and it is here only to measure how much."""

    n_splits: int = 5
    seed: int = 0

    def get_n_splits(self, *_args, **_kwargs) -> int:
        return self.n_splits

    def split(self, t1: pd.Series) -> Iterator[Split]:
        n = len(t1)
        order = np.random.default_rng(self.seed).permutation(n)
        for fold in np.array_split(order, self.n_splits):
            test = np.zeros(n, dtype=bool)
            test[fold] = True
            yield np.flatnonzero(~test), np.flatnonzero(test)


@dataclass(frozen=True)
class WalkForward:
    """Retrain every ``every`` sessions on the labels known by then, and predict the next block.

    The first test block starts ``min_train`` sessions into the data, or at ``start``. ``window``
    keeps only the last ``window`` sessions for training (a rolling window); by default the
    window expands. A training row's label must be final strictly before the block's first
    decision date. ``split`` takes that from ``t1``; the experiment runner passes each label's
    ``end`` instead, so that a triple barrier hit early waits for the rest of its day's labels
    (training on only the early hits would bias recent rows towards big moves).
    """

    every: int = 252
    min_train: int = 756
    window: int | None = None
    start: str | None = None

    def __post_init__(self) -> None:
        if self.every < 1 or self.min_train < 1:
            raise ValueError("every and min_train must be at least one session")
        if self.window is not None and self.window < 1:
            raise ValueError("the window must be at least one session")

    def get_n_splits(self, *_args, **_kwargs) -> int:
        raise TypeError("the number of walk-forward blocks depends on the dates: use blocks()")

    def blocks(self, dates) -> list[tuple[np.datetime64, np.datetime64]]:
        """First and last decision date of each test block, on this calendar."""
        calendar = np.unique(np.asarray(pd.DatetimeIndex(dates).as_unit("ns").to_numpy()))
        begin = int(np.searchsorted(calendar, _date(self.start))) if self.start is not None else self.min_train
        return [(calendar[i], calendar[min(i + self.every, len(calendar)) - 1])
                for i in range(begin, len(calendar), self.every)]

    def train_mask(self, t0: np.ndarray, final: np.ndarray, first, calendar: np.ndarray) -> np.ndarray:
        """The rows a model may train on before deciding on ``first``: labels final before it."""
        mask = final < first
        if self.window is not None:
            i = int(np.searchsorted(calendar, first))
            mask &= t0 >= calendar[max(i - self.window, 0)]
        return mask

    def split(self, t1: pd.Series, dates=None) -> Iterator[Split]:
        t0, end = label_times(t1)
        calendar = np.unique(t0 if dates is None else pd.DatetimeIndex(dates).as_unit("ns").to_numpy())
        for first, last in self.blocks(calendar):
            test = (t0 >= first) & (t0 <= last)
            train = self.train_mask(t0, end, first, calendar)
            if test.any() and train.any():
                yield np.flatnonzero(train), np.flatnonzero(test)
