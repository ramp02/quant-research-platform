"""Audits that prove features use no future data. They run on any panel: synthetic data in the
tests, the real store from ``quantlab features audit``.

**Truncation.** Cut the history at a date, recompute, and compare with the full-history values up
to the cut. A feature that looks ahead (a centred window, a negative shift, a full-sample
normalisation, an adjusted price level) changes when the future is removed. The comparison is exact:
features are evaluated window by window, so even the rounding must match.

**Lookback.** Recompute each feature at sampled bars from only its declared lookback of bars. It
must match the batch value exactly (the declaration is enough) and, with one bar fewer, be NaN (the
declaration is exact, so a live buffer holds nothing it does not need).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .inputs import Market, prepare
from .registry import FeatureSet


def _same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a == b) | (np.isnan(a) & np.isnan(b))


def _universe(panel: pd.DataFrame, benchmark: str | None, universe: list[str] | None) -> list[str]:
    if universe is not None:
        return list(universe)
    return sorted(s for s in panel["symbol"].unique() if s != benchmark)


def default_cuts(panel: pd.DataFrame, count: int = 8) -> list[pd.Timestamp]:
    """``count`` cut dates spread evenly through the panel's history (past the first year)."""
    dates = np.sort(panel["date"].unique())
    if len(dates) < 2:
        return []
    picks = np.linspace(min(260, len(dates) // 4), len(dates) - 2, count).astype(int)
    return [pd.Timestamp(dates[i]) for i in np.unique(picks)]


def truncation_audit(feature_set: FeatureSet, panel: pd.DataFrame, cuts: list | None = None,
                     benchmark: str | None = "SPY", universe: list[str] | None = None) -> pd.DataFrame:
    """Per feature: values compared and how many changed when the data after a cut was removed."""
    universe = _universe(panel, benchmark, universe)
    cuts = default_cuts(panel) if cuts is None else [pd.Timestamp(c) for c in cuts]
    full = feature_set.compute(panel, benchmark=benchmark, universe=universe)
    checked = dict.fromkeys(feature_set.names, 0)
    changed = dict.fromkeys(feature_set.names, 0)
    first_change: dict[str, pd.Timestamp | None] = dict.fromkeys(feature_set.names, None)
    for cut in cuts:
        part = feature_set.compute(panel[panel["date"] <= cut], benchmark=benchmark, universe=universe)
        reference = full.reindex(part.index)
        for name in feature_set.names:
            same = _same(part[name].to_numpy(float), reference[name].to_numpy(float))
            checked[name] += len(same)
            changed[name] += int((~same).sum())
            if not same.all() and first_change[name] is None:
                first_change[name] = cut
    return pd.DataFrame({
        "feature": feature_set.names,
        "cuts": len(cuts),
        "values_checked": [checked[n] for n in feature_set.names],
        "changed": [changed[n] for n in feature_set.names],
        "first_failing_cut": [first_change[n] for n in feature_set.names],
    })


def lookback_audit(feature_set: FeatureSet, panel: pd.DataFrame, benchmark: str | None = "SPY",
                   universe: list[str] | None = None, samples: int = 10, seed: int = 0) -> pd.DataFrame:
    """Per time-series feature: whether its declared lookback reproduces the batch value exactly
    (``sufficient``) and whether one bar fewer gives NaN (``exact``)."""
    universe = _universe(panel, benchmark, universe)
    market = None
    if benchmark is not None and feature_set.needs_market:
        bench = panel[panel["symbol"] == benchmark]
        market = Market.from_frame(bench) if not bench.empty else None
    rng = np.random.default_rng(seed)
    lookbacks = sorted({f.lookback for f in feature_set.features})
    sufficient = {f.name: 0 for f in feature_set.features}
    exact = {f.name: 0 for f in feature_set.features}
    tested = {f.name: 0 for f in feature_set.features}

    for symbol in universe:
        frame = panel[panel["symbol"] == symbol].sort_values("date").reset_index(drop=True)
        n = len(frame)
        if n <= feature_set.lookback:
            continue
        x = prepare(frame, market)
        batch = {f.name: f.compute(x) for f in feature_set.features}
        ends = rng.choice(np.arange(feature_set.lookback, n), size=min(samples, n - feature_set.lookback),
                          replace=False)
        for end in ends:
            for lookback in lookbacks:
                short = None
                window = prepare(frame.iloc[end - lookback + 1: end + 1], market)
                if lookback > 1:
                    short = prepare(frame.iloc[end - lookback + 2: end + 1], market)
                for f in feature_set.features:
                    if f.lookback != lookback:
                        continue
                    tested[f.name] += 1
                    value = f.compute(window)[-1]
                    sufficient[f.name] += bool(_same(np.array([value]), np.array([batch[f.name][end]]))[0])
                    exact[f.name] += short is None or bool(np.isnan(f.compute(short)[-1]))

    names = [f.name for f in feature_set.features]
    return pd.DataFrame({
        "feature": names,
        "lookback": [f.lookback for f in feature_set.features],
        "tested": [tested[n] for n in names],
        "sufficient": [tested[n] > 0 and sufficient[n] == tested[n] for n in names],
        "exact": [tested[n] > 0 and exact[n] == tested[n] for n in names],
    })
