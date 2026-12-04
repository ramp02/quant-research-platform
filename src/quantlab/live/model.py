"""The model a live trader runs, trained on a recorded session and saved as text.

Training does two things with one session (:func:`train`):

1. **Out of sample first.** The same walk-forward as Stage 5 scores every row with a model that
   never saw it. Those predictions decide whether the model is worth running at all, and they
   **calibrate** it: a least-squares line from prediction to the mid's actual change, in basis
   points, so the trader can compare a prediction with the spread it would pay. (The line is two
   numbers fitted on tens of thousands of out-of-sample rows.)
2. **Then on everything.** The model a trader runs is fitted on every labelled row, with its
   inputs z-scored by the mean and standard deviation of those rows (:func:`.models.fit_all`).

The saved model is JSON plus, for LightGBM, the booster's own text format: no pickle, so loading a
model cannot run code, and a model file can be read and diffed. The feature list and its
fingerprint are saved with it, and a trader refuses a model built for different features.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..lob import evaluate
from ..lob.features import FEATURES, FINGERPRINT, dataset, replay
from ..lob.store import Session
from ..models import Experiment, WalkForward, fit_all, walk_forward

KINDS = ("ridge", "lightgbm")
WALK = WalkForward(every=3000, min_train=9000)          # Stage 5's: retrain every 5 minutes after 15
STRIDE = 10


def _models():
    from ..lob.commands import LOB_MODELS

    return LOB_MODELS


@dataclass
class LiveModel:
    """Raw features in, a prediction and an expected move in basis points out."""

    kind: str
    features: list[str]
    mean: np.ndarray
    std: np.ndarray                         # NaN where a feature was constant in training
    clip: float
    slope: float                            # expected move (bps) = intercept + slope * prediction
    intercept: float
    info: dict = field(default_factory=dict)
    coef: np.ndarray | None = None          # ridge
    bias: float = 0.0
    booster: object = None                  # lightgbm

    def scale(self, X: np.ndarray) -> np.ndarray:
        """The training scaling (:class:`.models.Scaler`), row by row: z-scores, clipped, NaN to 0."""
        scaled = (np.asarray(X, dtype=float) - self.mean) / self.std
        return np.nan_to_num(np.clip(scaled, -self.clip, self.clip), nan=0.0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predictions for rows of raw features (columns in :attr:`features` order), on the
        training target's scale (a z-score of the mid's change)."""
        scaled = self.scale(np.atleast_2d(X))
        if self.kind == "ridge":
            # added up one input at a time, in a fixed order: a matrix product (or numpy's sum)
            # may add in another order for a different number of rows, and one row live must give
            # exactly what it gives in a batch
            total = np.full(len(scaled), self.bias)
            for j in range(scaled.shape[1]):
                total += scaled[:, j] * self.coef[j]
            return total
        return self.booster.predict(scaled)

    def expected_bps(self, prediction):
        return self.intercept + self.slope * prediction

    # ------------------------------------------------------------------ saving

    def save(self, folder: str | Path) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        meta = {"kind": self.kind, "features": self.features, "fingerprint": FINGERPRINT,
                "mean": [_number(v) for v in self.mean], "std": [_number(v) for v in self.std], "clip": self.clip,
                "slope": self.slope, "intercept": self.intercept, "info": self.info}
        if self.kind == "ridge":
            meta["coef"], meta["bias"] = [float(v) for v in self.coef], self.bias
        else:
            (folder / "model.txt").write_text(self.booster.model_to_string(), encoding="utf-8")
        (folder / "model.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
        return folder

    @classmethod
    def load(cls, folder: str | Path) -> "LiveModel":
        folder = Path(folder)
        meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        if meta["features"] != FEATURES or meta.get("fingerprint") != FINGERPRINT:
            raise ValueError(f"{folder} was trained on other features (fingerprint {meta.get('fingerprint')}, "
                             f"these are {FINGERPRINT}): train it again")
        model = cls(meta["kind"], meta["features"], _array(meta["mean"]), _array(meta["std"]), meta["clip"],
                    meta["slope"], meta["intercept"], meta["info"])
        if model.kind == "ridge":
            model.coef, model.bias = np.asarray(meta["coef"], dtype=float), float(meta["bias"])
        else:
            import lightgbm as lgb

            model.booster = lgb.Booster(model_str=(folder / "model.txt").read_text(encoding="utf-8"))
        return model


def _number(v: float) -> float | None:
    return None if math.isnan(v) else float(v)


def _array(values) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def calibrate(predictions: pd.Series, labels: pd.Series) -> tuple[float, float]:
    """Least squares of the label (bps) on the prediction: ``(slope, intercept)``."""
    frame = pd.concat({"p": predictions, "y": labels}, axis=1, join="inner").dropna()
    p, y = frame["p"].to_numpy(), frame["y"].to_numpy()
    pc = p - p.mean()
    slope = float(pc @ (y - y.mean()) / (pc @ pc)) if (pc @ pc) > 0 else 0.0
    return slope, float(y.mean() - slope * p.mean())


def train(session: Session, kind: str = "lightgbm", horizon_s: float = 5.0, grid_ms: int = 100,
          walk: WalkForward = WALK, stride: int = STRIDE, samples: pd.DataFrame | None = None
          ) -> tuple[LiveModel, Experiment, pd.DataFrame]:
    """Out-of-sample record, calibration and final fit on one session (see the module's notes).
    Returns the model, the walk-forward experiment, and the labelled rows it was scored on."""
    if kind not in KINDS:
        raise ValueError(f"live trading supports {', '.join(KINDS)}, not {kind!r}")
    samples = replay(session, grid_ms=grid_ms) if samples is None else samples
    data = dataset(samples, horizon_s, grid_ms, info={"session": session.name})
    started = time.perf_counter()
    experiment = walk_forward(_models()[kind](), data, walk, features=samples[FEATURES], stride=stride, scale="zscore")
    labels = data.frame[["label"]]
    slope, intercept = calibrate(experiment.predictions, labels["label"])
    scores = evaluate.score(experiment.predictions, labels, horizon_s)
    fitted, scaler, details = fit_all(_models()[kind](), data, features=samples[FEATURES], stride=stride)
    info = {
        "session": session.name, "horizon_s": horizon_s, "grid_ms": grid_ms, "model": fitted.label,
        "params": fitted.params(), "trained": details, "out_of_sample": scores,
        "walk_forward": {"every": walk.every, "min_train": walk.min_train, "stride": stride,
                         "folds": experiment.info["folds"]},
        "seconds": round(time.perf_counter() - started, 1), "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    model = LiveModel(kind, list(FEATURES), scaler.mean[FEATURES].to_numpy(dtype=float),
                      scaler.std[FEATURES].to_numpy(dtype=float), scaler.clip, slope, intercept, info)
    if kind == "ridge":
        model.coef, model.bias = fitted.coef[FEATURES].to_numpy(dtype=float), float(fitted.intercept)
    else:
        if fitted.columns != list(FEATURES):
            raise ValueError("the booster's inputs are not the features in order")
        import lightgbm

        model.booster = fitted.booster
        model.info["lightgbm"] = lightgbm.__version__
    return model, experiment, data.frame
