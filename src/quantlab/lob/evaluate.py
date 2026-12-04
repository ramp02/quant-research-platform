"""How well a score predicts the mid, measured without letting the future in.

Stage 2's IC ranks stocks against each other on each date. Here there are three symbols, and the
question is a different one: does a symbol's score, moment to moment, line up with its own next
move? That is a **time-series** correlation, and the obvious way to compute it leaks.

The obvious way correlates score and label within each minute, centring both on the minute's
mean. But the minute's mean holds the minute's future: a feature that looks back 30 seconds (the
mid against its recent mean, say) is, late in the minute, built from the very moves that early
labels in the minute are made of. Centring on a mean that includes them makes the feature look
mean-reverting when it is not: on a pure random walk (the noise market in the tests) such a
feature scored a t-statistic of -7. The bias shrinks with the window but never vanishes for the
whole sample either.

So nothing here is centred on a mean that includes the future:

* a feature is standardised with the mean and standard deviation of its symbol's **earlier** rows
  only (after a minute of burn-in), and clipped;
* the label is not centred at all: the mid of a market without drift has no expected change, and
  estimating its mean from the sample would leak again;
* model predictions need neither: the walk-forward runner already put them on a scale fitted to
  their training rows.

The IC is then the uncentred correlation over every row, ``sum(x y) / sqrt(sum(x^2) sum(y^2))``.
It is a sum over minutes, so each minute's share gives a series whose mean is the IC, and the
t-statistic uses Newey-West errors over it, with a lag for every minute a label spans.

A score that predicts the mid is not yet a strategy: taking liquidity costs the spread, so
:func:`edge_vs_spread` puts the predicted moves next to what it would cost to trade them.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..evaluate import newey_west_t

PERIOD = "1min"
BURN_IN = 600            # rows per symbol before a feature's own history is long enough to scale it
CLIP = 5.0


def causal_scale(frame: pd.DataFrame, columns: list[str], burn_in: int = BURN_IN, clip: float = CLIP) -> pd.DataFrame:
    """Each column centred and scaled with the mean and standard deviation of the same symbol's
    earlier rows only (rows must be in time order within each symbol). The first ``burn_in`` rows
    of each symbol, and rows whose history has no spread yet, are missing."""
    x = frame[list(columns)].astype(float)
    valid = x.notna()
    filled = x.where(valid, 0.0)
    symbols = frame.index.get_level_values("symbol")
    count = valid.groupby(symbols).cumsum() - valid
    total = filled.groupby(symbols).cumsum() - filled
    squares = (filled ** 2).groupby(symbols).cumsum() - filled ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = total / count
        std = np.sqrt((squares / count - mean ** 2).clip(lower=0))
        scaled = (x - mean) / std.where(std > 1e-12 * mean.abs().clip(lower=1))
    return scaled.where(count >= burn_in).clip(-clip, clip)


def minute_ic(frame: pd.DataFrame, columns: list[str], label: str = "label", period: str = PERIOD,
              scale: bool = True, burn_in: int = BURN_IN) -> pd.DataFrame:
    """Period x column table of each period's share of the IC: averaged over the periods, it is
    the uncentred correlation between the (causally scaled) column and the label over all rows.
    ``scale=False`` uses the columns as they are (predictions already on a causal scale)."""
    x = causal_scale(frame, columns, burn_in) if scale else frame[list(columns)].astype(float)
    y = frame[label].astype(float)
    use = pd.DataFrame(x.notna().to_numpy() & y.notna().to_numpy()[:, None], index=x.index, columns=x.columns)
    xs, ys = x.where(use, 0.0), use.mul(y.fillna(0.0), axis=0)
    norm = np.sqrt((xs ** 2).sum() * (ys ** 2).sum())
    minutes = pd.DatetimeIndex(frame.index.get_level_values("date")).floor(period)
    shares = (xs * ys).groupby(minutes).sum()
    counted = use.groupby(minutes).sum() > 0
    return (shares * counted.sum() / norm).where(counted).rename_axis("period")


def lags(horizon_s: float, period: str = PERIOD) -> int:
    """Newey-West lags: how many periods a label can reach into."""
    return max(math.ceil(horizon_s / pd.Timedelta(period).total_seconds()), 1)


def ic_table(frame: pd.DataFrame, columns: list[str], horizon_s: float, label: str = "label",
             period: str = PERIOD) -> pd.DataFrame:
    """One row per column: the IC, its Newey-West t-statistic, the share of minutes that
    contributed positively, and the number of minutes; strongest first."""
    shares = minute_ic(frame, columns, label, period)
    rows = []
    for c in columns:
        series = shares[c].dropna()
        rows.append({"feature": c, "ic": series.mean(), "t": newey_west_t(series, lags(horizon_s, period)),
                     "positive": (series > 0).mean(), "minutes": len(series)})
    out = pd.DataFrame(rows)
    return out.reindex(out["t"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def buckets(frame: pd.DataFrame, column: str, label: str = "label", n: int = 10) -> pd.DataFrame:
    """The label's average in each of ``n`` equal-count buckets of ``column``, with a standard error
    (rows within a bucket overlap in time, so read it as a lower bound on the uncertainty)."""
    data = frame[[column, label]].dropna()
    bucket = pd.qcut(data[column].rank(method="first"), n, labels=False)
    grouped = data.groupby(bucket)
    out = pd.DataFrame({"low": grouped[column].min(), "high": grouped[column].max(), "mean": grouped[column].mean(),
                        "label": grouped[label].mean(), "error": grouped[label].sem(), "rows": grouped.size()})
    return out.rename_axis("bucket")


def microprice_fit(frame: pd.DataFrame, label: str = "label") -> dict:
    """Least squares of the mid's change on the microprice's distance from the mid (both in bps).
    A slope of 1 would make the microprice an unbiased forecast of where the mid goes; 0, no
    forecast at all. (The offset depends on the book now, not on its history, so centring it on
    the sample mean leaks next to nothing.)"""
    data = frame[["micro_offset_bps", label]].dropna()
    x, y = data["micro_offset_bps"].to_numpy(), data[label].to_numpy()
    xc = x - x.mean()
    slope = float(xc @ (y - y.mean()) / (xc @ xc)) if (xc @ xc) > 0 else float("nan")
    fitted = y.mean() + slope * xc
    r2 = 1 - float(((y - fitted) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return {"slope": slope, "intercept": float(y.mean() - slope * x.mean()), "r2": r2, "rows": int(len(data))}


def score(predictions: pd.Series, labels: pd.DataFrame, horizon_s: float, period: str = PERIOD) -> dict:
    """Out-of-sample quality of predictions against the realised labels: the IC with its
    t-statistic, the share of minutes that contributed positively, and the hit rate (the sign was
    right, among rows where the mid moved)."""
    frame = pd.concat({"prediction": predictions, "label": labels["label"]}, axis=1, join="inner").dropna()
    shares = minute_ic(frame, ["prediction"], "label", period, scale=False)["prediction"].dropna()
    moved = frame[frame["label"] != 0]
    return {
        "ic": float(shares.mean()), "ic_t": newey_west_t(shares, lags(horizon_s, period)),
        "ic_positive": float((shares > 0).mean()), "minutes": int(len(shares)),
        "hit_rate": float((np.sign(moved["prediction"]) == np.sign(moved["label"])).mean()),
        "rows": int(len(frame)),
    }


def edge_vs_spread(predictions: pd.Series, labels: pd.DataFrame, spread_bps: pd.Series,
                   quantiles=(0.0, 0.5, 0.8, 0.9, 0.95, 0.99)) -> pd.DataFrame:
    """What trading on the strongest predictions would earn. For each quantile q, the rows whose
    absolute prediction is in the top ``1 - q``: the mid's average move in the predicted direction
    (gross, bps), the spread there, and what is left after crossing it (buying at the ask and
    selling at the bid costs one full spread for the round trip). The thresholds come from the
    whole sample, so this describes the predictions; it is not a strategy that could have run."""
    frame = pd.concat({"prediction": predictions, "label": labels["label"], "spread": spread_bps},
                      axis=1, join="inner").dropna()
    strength = frame["prediction"].abs()
    rows = []
    for q in quantiles:
        chosen = frame[strength >= strength.quantile(q)] if q > 0 else frame
        direction = np.sign(chosen["prediction"])
        moved = chosen["label"] != 0
        rows.append({"top": f"{1 - q:.0%}", "rows": int(len(chosen)),
                     "gross_bps": float((direction * chosen["label"]).mean()),
                     "spread_bps": float(chosen["spread"].mean()),
                     "net_bps": float((direction * chosen["label"]).mean() - chosen["spread"].mean()),
                     "hit_rate": float((direction[moved] == np.sign(chosen["label"][moved])).mean())})
    return pd.DataFrame(rows)
