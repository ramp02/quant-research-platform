"""Gradient-boosted trees (LightGBM).

Trees suit these inputs: they need no scaling, ignore features that do not help, and can find
interactions a linear model cannot (momentum that only works in calm stocks, say). They can also
memorise, which is what makes leaky validation look so good with them. So every fit is
deliberately conservative: shallow trees, large leaves, row and feature subsampling, L2 shrinkage,
and early stopping on a purged holdout of the most recent dates. Once early stopping has chosen
the number of trees, the model is refitted on the whole window, so the most recent year is used
for fitting as well as for choosing.

Every fit is deterministic (``deterministic=True``, column-wise histograms and a fixed seed), so a
walk-forward run can be reproduced bit for bit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Model
from .preprocess import TrainingSet


class LightGBM(Model):
    name = "lightgbm"

    def __init__(self, trees: int = 1000, learning_rate: float = 0.02, leaves: int = 15, min_leaf: int = 500,
                 subsample: float = 0.7, colsample: float = 0.7, l2: float = 10.0, patience: int = 100,
                 valid: float = 0.2, seed: int = 0, threads: int = 0):
        self.trees, self.learning_rate, self.leaves, self.min_leaf = trees, learning_rate, leaves, min_leaf
        self.subsample, self.colsample, self.l2 = subsample, colsample, l2
        self.patience, self.valid, self.seed, self.threads = patience, valid, seed, threads
        self.booster = None
        self.rounds = trees

    def params(self) -> dict:
        return {"trees": self.trees, "learning_rate": self.learning_rate, "leaves": self.leaves,
                "min_leaf": self.min_leaf, "subsample": self.subsample, "colsample": self.colsample,
                "l2": self.l2, "patience": self.patience, "valid": self.valid, "seed": self.seed,
                "threads": self.threads}

    def _booster_params(self) -> dict:
        return {
            "objective": "regression", "learning_rate": self.learning_rate, "num_leaves": self.leaves,
            "min_data_in_leaf": self.min_leaf, "bagging_fraction": self.subsample, "bagging_freq": 1,
            "feature_fraction": self.colsample, "lambda_l2": self.l2, "seed": self.seed,
            "deterministic": True, "force_col_wise": True, "num_threads": self.threads, "verbose": -1,
        }

    @staticmethod
    def _dataset(data: TrainingSet):
        import lightgbm as lgb

        return lgb.Dataset(data.X.to_numpy(dtype=float), data.y, weight=data.weight,
                           feature_name=[str(c) for c in data.X.columns], free_raw_data=False)

    def fit(self, data: TrainingSet) -> "LightGBM":
        import lightgbm as lgb

        params = self._booster_params()
        self.rounds = self.trees
        if self.valid and self.patience:
            fit, valid = data.holdout(self.valid)
            if len(fit) and len(valid):
                train_set = self._dataset(fit)
                chooser = lgb.train(params, train_set, self.trees,
                                    valid_sets=[lgb.Dataset(valid.X.to_numpy(dtype=float), valid.y,
                                                            weight=valid.weight, reference=train_set)],
                                    callbacks=[lgb.early_stopping(self.patience, verbose=False)])
                self.rounds = max(int(chooser.best_iteration or self.trees), 1)
        self.booster = lgb.train(params, self._dataset(data), self.rounds)
        self.columns = [str(c) for c in data.X.columns]
        return self

    def predict(self, X: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        return self.booster.predict(X[self.columns].to_numpy(dtype=float))

    def describe(self) -> dict:
        return {"trees": self.rounds}

    def importance(self, X: pd.DataFrame, context: pd.DataFrame | None = None) -> pd.Series:
        """Mean absolute SHAP value of each input over these rows (LightGBM's exact tree SHAP)."""
        contributions = self.booster.predict(X[self.columns].to_numpy(dtype=float), pred_contrib=True)
        return pd.Series(np.abs(contributions[:, :-1]).mean(axis=0), index=self.columns)
