"""Stage 4: models, validated as if the future were unknown.

Cross-validation that respects overlapping labels (:mod:`.cv`), cross-sectional inputs and targets
(:mod:`.preprocess`), a baseline, a linear model, gradient-boosted trees and two neural networks,
an experiment runner that only ever scores rows a model never trained on (:mod:`.experiment`),
and MLflow tracking (:mod:`.tracking`). LightGBM, PyTorch and MLflow are imported only when used.
"""

from .base import FeatureModel, Model, Ridge
from .boosting import LightGBM
from .cv import PurgedKFold, ShuffledKFold, WalkForward
from .experiment import Experiment, cross_validate, fit_all, walk_forward
from .neural import LSTM, MLP
from .preprocess import Scaler, TrainingSet, cross_sectional_ranks, default_inputs

#: Model names for the command line, each with its default settings.
MODELS = {
    "momentum": lambda: FeatureModel("mom_12_1"),
    "ridge": Ridge,
    "lightgbm": LightGBM,
    "mlp": MLP,
    "lstm": LSTM,
}

__all__ = [
    "Experiment", "FeatureModel", "LightGBM", "LSTM", "MLP", "MODELS", "Model", "PurgedKFold", "Ridge", "Scaler",
    "ShuffledKFold", "TrainingSet", "WalkForward", "cross_sectional_ranks", "cross_validate", "default_inputs",
    "fit_all", "walk_forward",
]
