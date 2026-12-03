"""The model interface, a linear model, and the no-learning baseline.

A model scores ``(date, symbol)`` rows: a higher score means the stock is expected to do better
than the others that day. Models are fitted afresh in every fold, so :meth:`Model.clone` returns
an unfitted copy with the same parameters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from .preprocess import TrainingSet


class Model(ABC):
    name = "model"

    @abstractmethod
    def fit(self, data: TrainingSet) -> "Model":
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        """Scores for the rows of ``X`` (indexed by ``(date, symbol)``, columns as in training)."""

    def params(self) -> dict:
        """The constructor's arguments: enough to rebuild the model."""
        return {}

    def clone(self) -> "Model":
        return type(self)(**self.params())

    def describe(self) -> dict:
        """What the last fit chose (the number of trees or epochs, say), for the fold table."""
        return {}

    def importance(self, X: pd.DataFrame, context: pd.DataFrame | None = None) -> pd.Series | None:
        """How much each input drove the predictions for ``X``, if the model can say."""
        return None

    @property
    def label(self) -> str:
        inner = ", ".join(f"{k}={v}" for k, v in self.params().items())
        return f"{self.name}({inner})"


class Ridge(Model):
    """Weighted ridge regression: minimises the weighted mean squared error plus ``alpha`` times
    the squared coefficients, with an unpenalised intercept. The inputs are ranks on one scale,
    so a single ``alpha`` treats every feature alike."""

    name = "ridge"

    def __init__(self, alpha: float = 1.0):
        if alpha < 0:
            raise ValueError("alpha cannot be negative")
        self.alpha = alpha
        self.coef: pd.Series | None = None
        self.intercept = 0.0

    def fit(self, data: TrainingSet) -> "Ridge":
        X = data.X.to_numpy(dtype=float)
        w = np.asarray(data.weight, dtype=float)
        w = w / w.sum()
        x_mean, y_mean = w @ X, float(w @ data.y)
        Xc, yc = X - x_mean, data.y - y_mean
        gram = Xc.T @ (Xc * w[:, None]) + self.alpha * np.eye(X.shape[1])
        beta = np.linalg.solve(gram, Xc.T @ (yc * w))
        self.coef = pd.Series(beta, index=data.X.columns)
        self.intercept = y_mean - float(x_mean @ beta)
        return self

    def predict(self, X: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        return X[self.coef.index].to_numpy(dtype=float) @ self.coef.to_numpy() + self.intercept

    def params(self) -> dict:
        return {"alpha": self.alpha}

    def importance(self, X: pd.DataFrame, context: pd.DataFrame | None = None) -> pd.Series:
        # each input's average absolute contribution to these predictions
        values = X[self.coef.index].to_numpy(dtype=float)
        return pd.Series(np.abs(values - values.mean(axis=0)).mean(axis=0) * np.abs(self.coef.to_numpy()),
                         index=self.coef.index)


class FeatureModel(Model):
    """No learning at all: the score is one input's cross-sectional rank (``sign=-1`` reverses
    it). The baseline every model has to beat; naive momentum is ``FeatureModel("mom_12_1")``."""

    name = "feature"

    def __init__(self, feature: str = "mom_12_1", sign: int = 1):
        if sign not in (1, -1):
            raise ValueError("sign must be 1 or -1")
        self.feature = feature
        self.sign = sign

    def fit(self, data: TrainingSet) -> "FeatureModel":
        if self.feature not in data.X.columns:
            raise KeyError(f"{self.feature} is not among the model inputs")
        return self

    def predict(self, X: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        return self.sign * X[self.feature].to_numpy(dtype=float)

    def params(self) -> dict:
        return {"feature": self.feature, "sign": self.sign}
