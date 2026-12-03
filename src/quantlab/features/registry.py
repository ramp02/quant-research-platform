"""Feature definitions and the feature set that computes them.

A :class:`Feature` is a function from one symbol's :class:`~quantlab.features.inputs.Inputs` to one
value per bar, plus its **lookback**: how many bars (counting the current one) it reads. Declaring
the lookback lets a live engine keep only a short buffer per symbol, and the tests check every
declared lookback is enough to reproduce the batch value exactly.

A :class:`CrossSectional` feature ranks a time-series feature across the universe on each date
(0 = lowest, 1 = highest). It uses only same-day values, so it stays causal.

The feature set's **fingerprint** hashes every feature's name, parameters, lookback and source
code, plus the input-preparation code. A saved dataset records it, so a dataset built by different
feature code can never be mistaken for a current one.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from . import inputs as inputs_module
from . import windows as windows_module
from .inputs import Inputs, Market, prepare


@dataclass(frozen=True)
class Feature:
    name: str
    fn: Callable[[Inputs], np.ndarray]
    lookback: int
    group: str = "other"
    description: str = ""
    params: tuple = ()
    needs_market: bool = False

    def compute(self, x: Inputs) -> np.ndarray:
        if self.needs_market and x.mkt_lr is None:
            return np.full(x.n, np.nan)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            # a copy: the result may be read-only (pandas copy-on-write) or one of the shared inputs
            values = np.array(self.fn(x), dtype=float)
        if values.shape != (x.n,):
            raise ValueError(f"feature {self.name} returned shape {values.shape}, expected ({x.n},)")
        values[np.isinf(values)] = np.nan
        return values


@dataclass(frozen=True)
class CrossSectional:
    base: str

    @property
    def name(self) -> str:
        return f"{self.base}_csr"


@dataclass
class FeatureSet:
    features: list[Feature]
    cross_sectional: list[CrossSectional] = field(default_factory=list)
    name: str = "default"

    def __post_init__(self) -> None:
        names = [f.name for f in self.features] + [c.name for c in self.cross_sectional]
        if len(set(names)) != len(names):
            raise ValueError("feature names must be unique")
        missing = {c.base for c in self.cross_sectional} - {f.name for f in self.features}
        if missing:
            raise ValueError(f"cross-sectional features need time-series features {sorted(missing)}")

    # ------------------------------------------------------------------ description

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.features] + [c.name for c in self.cross_sectional]

    @property
    def lookback(self) -> int:
        """Bars of history a live engine must keep per symbol to compute every feature exactly."""
        return max(f.lookback for f in self.features)

    @property
    def needs_market(self) -> bool:
        return any(f.needs_market for f in self.features)

    def subset(self, names: list[str]) -> "FeatureSet":
        keep = set(names)
        return FeatureSet([f for f in self.features if f.name in keep],
                          [c for c in self.cross_sectional if c.name in keep and c.base in keep], self.name)

    def describe(self) -> pd.DataFrame:
        rows = [(f.name, f.group, f.lookback, f.description) for f in self.features]
        by_name = {f.name: f for f in self.features}
        rows += [(c.name, "cross-sectional", by_name[c.base].lookback,
                  f"rank of {c.base} across the universe that day (0 to 1)") for c in self.cross_sectional]
        return pd.DataFrame(rows, columns=["name", "group", "lookback", "description"])

    @property
    def fingerprint(self) -> str:
        spec = {
            "features": [
                {"name": f.name, "lookback": f.lookback, "params": [list(map(str, p)) for p in f.params],
                 "market": f.needs_market, "code": _source(f.fn)}
                for f in self.features
            ],
            "cross_sectional": [c.base for c in self.cross_sectional],
            "inputs": inspect.getsource(inputs_module.prepare) + inspect.getsource(inputs_module.align_market),
            "windows": inspect.getsource(windows_module),
        }
        return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]

    # ------------------------------------------------------------------ computing

    def compute_symbol(self, frame: pd.DataFrame, market: Market | None = None) -> pd.DataFrame:
        """Time-series features for one symbol's panel rows; indexed by date."""
        x = prepare(frame, market)
        return pd.DataFrame({f.name: f.compute(x) for f in self.features}, index=x.dates)

    def compute(self, panel: pd.DataFrame, benchmark: str | None = None,
                universe: list[str] | None = None) -> pd.DataFrame:
        """Every feature for every universe symbol, indexed by ``(date, symbol)``.

        ``benchmark`` (e.g. SPY) supplies the market returns for market-relative features and is
        left out of the universe unless ``universe`` names it.
        """
        market = None
        if benchmark is not None and self.needs_market:
            bench = panel[panel["symbol"] == benchmark]
            if not bench.empty:
                market = Market.from_frame(bench)
        symbols = universe if universe is not None else [s for s in panel["symbol"].unique() if s != benchmark]
        frames = []
        for symbol, frame in panel[panel["symbol"].isin(symbols)].groupby("symbol", sort=True):
            out = self.compute_symbol(frame, market)
            out.index = pd.MultiIndex.from_arrays([out.index, np.full(len(out), symbol)], names=["date", "symbol"])
            frames.append(out)
        if not frames:
            return pd.DataFrame(columns=self.names, index=pd.MultiIndex.from_arrays([[], []], names=["date", "symbol"]))
        result = pd.concat(frames).sort_index()
        for c in self.cross_sectional:
            result[c.name] = result.groupby(level="date")[c.base].rank(pct=True)
        return result[self.names]


def _source(fn: Callable) -> str:
    target = getattr(fn, "func", fn)  # functools.partial
    try:
        code = inspect.getsource(target)
    except (OSError, TypeError):
        code = repr(target)
    args = getattr(fn, "args", ()), sorted(getattr(fn, "keywords", {}).items())
    return code + repr(args)
