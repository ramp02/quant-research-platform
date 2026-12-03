"""Neural networks (PyTorch): a feed-forward network on today's inputs, and an LSTM that reads each
stock's last ``lookback`` days of inputs.

Both train the same way: weighted mean squared error on the ranked target, AdamW with weight decay,
dropout, minibatches in a seeded order, and early stopping on a purged holdout of the most recent
dates. A second run then refits the whole window for the chosen number of epochs. They run on the
CPU: networks this small train on 150,000 rows in seconds there, and a CPU run with a fixed seed
is reproducible bit for bit.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .base import Model
from .preprocess import TrainingSet

PREDICT_BATCH = 2048


class Sequences:
    """For each ``(date, symbol)`` row, the inputs of that stock's last ``lookback`` rows up to and
    including it, oldest first, with zeros before the stock's first row.

    ``context`` holds the causal inputs of every row, so a window that ends on a row's own date
    only ever looks back.
    """

    def __init__(self, context: pd.DataFrame, lookback: int):
        if lookback < 1:
            raise ValueError("lookback must be at least one row")
        ordered = context.sort_index(level=["symbol", "date"])
        self.values = ordered.to_numpy(dtype=np.float32)
        codes, _ = pd.factorize(ordered.index.get_level_values("symbol"))
        starts = np.r_[0, np.flatnonzero(np.diff(codes)) + 1]
        self.first = np.repeat(starts, np.diff(np.r_[starts, len(codes)]))
        self.position = pd.Series(np.arange(len(ordered)), index=ordered.index)
        self.lookback = lookback

    def positions(self, index: pd.MultiIndex) -> np.ndarray:
        found = self.position.reindex(index)
        if found.isna().any():
            raise KeyError("rows missing from the context")
        return found.to_numpy(dtype=np.int64)

    def windows(self, positions: np.ndarray) -> np.ndarray:
        rows = positions[:, None] + np.arange(1 - self.lookback, 1)[None, :]
        first = self.first[positions][:, None]
        out = self.values[np.maximum(rows, first)]
        out[rows < first] = 0.0
        return out


class _Network(Model):
    def __init__(self, epochs: int, batch: int, lr: float, weight_decay: float, dropout: float, patience: int,
                 valid: float, seed: int, threads: int):
        self.epochs, self.batch, self.lr, self.weight_decay = epochs, batch, lr, weight_decay
        self.dropout, self.patience, self.valid, self.seed, self.threads = dropout, patience, valid, seed, threads
        self.net = None
        self.chosen_epochs = epochs
        self.columns: list[str] = []

    def _common(self) -> dict:
        return {"epochs": self.epochs, "batch": self.batch, "lr": self.lr, "weight_decay": self.weight_decay,
                "dropout": self.dropout, "patience": self.patience, "valid": self.valid, "seed": self.seed,
                "threads": self.threads}

    # ------------------------------------------------------------------ to be provided

    def _build(self, inputs: int):
        raise NotImplementedError

    def _batches(self, X: pd.DataFrame, context: pd.DataFrame | None):
        """A function from row numbers of ``X`` to a float32 array of network inputs."""
        raise NotImplementedError

    # ------------------------------------------------------------------ training

    def fit(self, data: TrainingSet) -> "_Network":
        self.columns = [str(c) for c in data.X.columns]
        with _Settings(self.threads):
            epochs = self.epochs
            if self.valid and self.patience:
                fit, valid = data.holdout(self.valid)
                if len(fit) and len(valid):
                    epochs = self._run(fit, self.epochs, valid)
            self.chosen_epochs = epochs
            self._run(data, epochs)
        return self

    def _run(self, data: TrainingSet, epochs: int, valid: TrainingSet | None = None) -> int:
        """Trains a fresh network; with ``valid``, stops when it stops improving and returns the
        best number of epochs."""
        import torch

        torch.manual_seed(self.seed)
        self.net = self._build(len(self.columns))
        optimiser = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        inputs = self._batches(data.X, data.context)
        y = torch.from_numpy(np.asarray(data.y, dtype=np.float32))
        w = np.asarray(data.weight, dtype=np.float64)
        w = torch.from_numpy((w / w.mean()).astype(np.float32))
        if valid is not None:
            valid_inputs = self._batches(valid.X, valid.context)
            valid_y = np.asarray(valid.y, dtype=np.float64)
            valid_w = np.asarray(valid.weight, dtype=np.float64)
        best_loss, best_epochs = math.inf, 0
        for epoch in range(epochs):
            self.net.train()
            order = np.random.default_rng([self.seed, epoch]).permutation(len(y))
            for start in range(0, len(order), self.batch):
                rows = order[start:start + self.batch]
                optimiser.zero_grad()
                error = self.net(torch.from_numpy(inputs(rows))) - y[rows]
                loss = (w[rows] * error ** 2).sum() / w[rows].sum()
                loss.backward()
                optimiser.step()
            if valid is not None:
                predicted = self._predict(valid_inputs, len(valid_y))
                score = float(valid_w @ (predicted - valid_y) ** 2 / valid_w.sum())
                if score < best_loss:
                    best_loss, best_epochs = score, epoch + 1
                elif epoch + 1 - best_epochs >= self.patience:
                    break
        return max(best_epochs, 1)

    def _predict(self, inputs, n: int) -> np.ndarray:
        """Scores in batches of one fixed shape, padded with zeros. Matrix kernels pick their code
        path by shape, so a row scored among 38 others can round differently from the same row
        among 500; with one shape, a row's score depends on that row alone."""
        import torch

        self.net.eval()
        out = np.empty(n)
        with torch.no_grad():
            for start in range(0, n, PREDICT_BATCH):
                rows = np.arange(start, min(start + PREDICT_BATCH, n))
                batch = inputs(rows)
                padded = np.zeros((PREDICT_BATCH, *batch.shape[1:]), dtype=np.float32)
                padded[:len(rows)] = batch
                out[rows] = self.net(torch.from_numpy(padded)).numpy()[:len(rows)]
        return out

    def predict(self, X: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        with _Settings(self.threads):
            return self._predict(self._batches(X[self.columns], context), len(X))

    def describe(self) -> dict:
        return {"epochs": self.chosen_epochs}


class MLP(_Network):
    """A feed-forward network on each row's inputs: ``hidden`` ReLU layers with dropout."""

    name = "mlp"

    def __init__(self, hidden: tuple[int, ...] = (64, 32), epochs: int = 50, batch: int = 1024, lr: float = 1e-3,
                 weight_decay: float = 1e-3, dropout: float = 0.1, patience: int = 5, valid: float = 0.2,
                 seed: int = 0, threads: int = 0):
        super().__init__(epochs, batch, lr, weight_decay, dropout, patience, valid, seed, threads)
        self.hidden = tuple(int(h) for h in hidden)

    def params(self) -> dict:
        return {"hidden": self.hidden, **self._common()}

    def _build(self, inputs: int):
        from torch import nn

        layers, width = [], inputs
        for size in self.hidden:
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(self.dropout)]
            width = size
        return _Squeeze(nn.Sequential(*layers, nn.Linear(width, 1)))

    def _batches(self, X: pd.DataFrame, context: pd.DataFrame | None):
        values = X.to_numpy(dtype=np.float32)
        return lambda rows: values[rows]


class LSTM(_Network):
    """An LSTM over each stock's last ``lookback`` days of inputs; the last hidden state, through
    dropout, gives the score. Needs the full input frame as context, which the experiment runner
    passes."""

    name = "lstm"

    def __init__(self, lookback: int = 20, hidden: int = 32, epochs: int = 30, batch: int = 1024, lr: float = 1e-3,
                 weight_decay: float = 1e-3, dropout: float = 0.1, patience: int = 4, valid: float = 0.2,
                 seed: int = 0, threads: int = 0):
        super().__init__(epochs, batch, lr, weight_decay, dropout, patience, valid, seed, threads)
        self.lookback, self.hidden = lookback, hidden
        self._context: pd.DataFrame | None = None
        self._sequences: Sequences | None = None

    def params(self) -> dict:
        return {"lookback": self.lookback, "hidden": self.hidden, **self._common()}

    def _build(self, inputs: int):
        from torch import nn

        class Net(nn.Module):
            def __init__(self, hidden: int, dropout: float):
                super().__init__()
                self.lstm = nn.LSTM(inputs, hidden, batch_first=True)
                self.drop = nn.Dropout(dropout)
                self.out = nn.Linear(hidden, 1)

            def forward(self, x):
                _, (state, _) = self.lstm(x)
                return self.out(self.drop(state[-1])).squeeze(-1)

        return Net(self.hidden, self.dropout)

    def _batches(self, X: pd.DataFrame, context: pd.DataFrame | None):
        if context is None:
            raise ValueError("the LSTM needs the input history of every stock (context)")
        if context is not self._context:
            self._context, self._sequences = context, Sequences(context[self.columns], self.lookback)
        sequences = self._sequences
        positions = sequences.positions(X.index)
        return lambda rows: sequences.windows(positions[rows])


class _Settings:
    """Deterministic algorithms and, if asked, a fixed thread count, for the duration of a fit."""

    def __init__(self, threads: int):
        self.threads = threads

    def __enter__(self):
        import torch

        self.deterministic = torch.are_deterministic_algorithms_enabled()
        self.previous_threads = torch.get_num_threads()
        torch.use_deterministic_algorithms(True)
        if self.threads:
            torch.set_num_threads(self.threads)
        return self

    def __exit__(self, *exc):
        import torch

        torch.use_deterministic_algorithms(self.deterministic)
        torch.set_num_threads(self.previous_threads)
        return False


def _Squeeze(inner):
    from torch import nn

    class Squeeze(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return self.inner(x).squeeze(-1)

    return Squeeze()
