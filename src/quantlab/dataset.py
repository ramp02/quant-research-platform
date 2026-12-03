"""Training datasets: features at ``t`` joined to labels that start after ``t``.

:func:`build` is the only place features and labels meet, so it is where leaks are checked:

* every label's exit date ``t1`` must be after its feature date (a label known by the decision
  time would be a leak), checked on every build, not just in tests;
* rows inside the warm-up (a feature still NaN) or whose label is not yet known (the last
  ``horizon`` bars) are dropped, never filled;
* each row gets a sample weight, its label's *uniqueness*: overlapping labels share information, so
  ten overlapping 10-day labels are not worth ten independent observations.

A saved dataset records the feature-set fingerprint, the label spec and the data snapshot it was
built from, in the Parquet file's own metadata.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .features.registry import FeatureSet
from .labels import LabelSpec, make_labels, uniqueness

META_KEY = b"quantlab"
LABEL_COLUMNS = ["label", "ret", "entry", "t1", "end", "weight"]


class LeakError(AssertionError):
    """A dataset row whose label was known by its own decision time."""


@dataclass
class Dataset:
    frame: pd.DataFrame          # index (date, symbol); feature columns then LABEL_COLUMNS
    features: list[str]
    info: dict = field(default_factory=dict)

    @property
    def X(self) -> pd.DataFrame:
        return self.frame[self.features]

    @property
    def y(self) -> pd.Series:
        return self.frame["label"]

    @property
    def t1(self) -> pd.Series:
        return self.frame["t1"]

    @property
    def weight(self) -> pd.Series:
        return self.frame["weight"]

    def __len__(self) -> int:
        return len(self.frame)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(self.frame.reset_index(), preserve_index=False)
        meta = dict(table.schema.metadata or {})
        meta[META_KEY] = json.dumps({**self.info, "features": self.features}, default=str).encode()
        tmp = path.with_suffix(path.suffix + ".tmp")
        pq.write_table(table.replace_schema_metadata(meta), tmp)
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Dataset":
        table = pq.read_table(path)
        info = json.loads(table.schema.metadata[META_KEY])
        features = info.pop("features")
        frame = table.to_pandas().set_index(["date", "symbol"])
        return cls(frame, features, info)


def build(panel: pd.DataFrame, feature_set: FeatureSet, label: LabelSpec, benchmark: str | None = "SPY",
          universe: list[str] | None = None, start: str | None = None, end: str | None = None,
          info: dict | None = None, features: pd.DataFrame | None = None) -> Dataset:
    """Features and labels for every universe symbol, from ``start`` to ``end`` (decision dates).

    ``panel`` should hold the full history: features need up to a year of warm-up before ``start``.
    ``features`` may pass in ``feature_set.compute(panel, ...)`` when it has already been computed.
    """
    if universe is None:
        universe = sorted(s for s in panel["symbol"].unique() if s != benchmark)
    if features is None:
        features = feature_set.compute(panel, benchmark=benchmark, universe=universe)
    else:
        features = features[feature_set.names]
        features = features[features.index.get_level_values("symbol").isin(universe)]
    labels = make_labels(panel, label, benchmark=benchmark, universe=universe)
    frame = features.join(labels, how="inner")

    dates = frame.index.get_level_values("date")
    keep = np.ones(len(frame), dtype=bool)
    if start is not None:
        keep &= dates >= pd.Timestamp(start)
    if end is not None:
        keep &= dates <= pd.Timestamp(end)
    rows_in_range = int(keep.sum())
    keep &= frame[feature_set.names].notna().all(axis=1).to_numpy() & frame["label"].notna().to_numpy()
    frame = frame[keep].copy()

    check_no_leak(frame)
    frame["weight"] = _weights(frame)
    frame = frame[feature_set.names + LABEL_COLUMNS]

    meta = {
        "feature_set": feature_set.name,
        "fingerprint": feature_set.fingerprint,
        "label": label.to_dict(),
        "label_name": label.name,
        "benchmark": benchmark,
        "universe": universe,
        "start": str(frame.index.get_level_values("date").min().date()) if len(frame) else None,
        "end": str(frame.index.get_level_values("date").max().date()) if len(frame) else None,
        "rows": len(frame),
        "rows_dropped_warmup_or_unlabelled": rows_in_range - len(frame),
        "decision": "features use data up to the close of the row's date; labels enter at the next open",
        "built_at": pd.Timestamp.now(tz="UTC").isoformat(),
        **(info or {}),
    }
    return Dataset(frame, feature_set.names, meta)


def check_no_leak(frame: pd.DataFrame) -> None:
    """Every label must start after, and end after, its row's decision date."""
    dates = frame.index.get_level_values("date")
    if not (frame["entry"].to_numpy() > dates.to_numpy()).all():
        raise LeakError("a label enters on or before its own decision date")
    if not (frame["t1"].to_numpy() > dates.to_numpy()).all():
        raise LeakError("a label is known on or before its own decision date")
    if "end" in frame and not (frame["end"].to_numpy() >= frame["t1"].to_numpy()).all():
        raise LeakError("a label's horizon ends before its outcome is known")


def _weights(frame: pd.DataFrame) -> np.ndarray:
    """Average uniqueness of each row's label among the rows of the same symbol."""
    out = np.empty(len(frame))
    positions = np.arange(len(frame))
    symbols = frame.index.get_level_values("symbol")
    for symbol in symbols.unique():
        rows = positions[symbols == symbol]
        bar = frame["bar"].to_numpy()[rows].astype(int)
        exit_bar = frame["exit_bar"].to_numpy()[rows].astype(int)
        out[rows] = uniqueness(bar + 1, exit_bar, int(exit_bar.max()) + 1)
    return out
