"""What a model is trained to predict.

**Timing.** Features for day ``t`` use everything up to and including the close of ``t``. A
decision made then can only be executed at the *next* open, so every label starts there::

    ... close t-1 | open t ...... close t | open t+1 ......................... open t+1+h
    features use everything up to here --->| enter here            exit here (or at a barrier)

Starting the label at the close of ``t`` instead would assume trading at a price that was used to
make the decision; that one-bar slip is a classic source of backtests that cannot be reproduced.

Label kinds (all built from open-to-open total returns, so splits and dividends are handled):

``forward``         the return from the next open to the open ``h`` bars later
``excess``          the same minus the benchmark's return over the same dates
``demeaned``        the same minus the average across the universe that day (market-neutral)
``triple_barrier``  +1 or -1 if the price first moves up or down by ``upper`` / ``lower`` times the
                    trailing volatility over the horizon, else the sign at the end of the horizon
                    (Lopez de Prado). The exit is wherever a barrier was hit, so ``t1`` varies.

Every label records ``t1``, the date its outcome is known (its exit), and ``end``, the end of its
full horizon. They differ only for a triple barrier hit early: its outcome is known at ``t1``, but
until ``end`` other labels from the same day may still be open. Labels that overlap in time share
information; :func:`uniqueness` measures how much, for sample weights. Stage 4's purged
cross-validation uses ``t1`` to keep training labels from overlapping the test period, and its
walk-forward trains only on labels whose ``end`` has passed, the rule the dataset builder applies
at the end of the data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .features.inputs import Inputs, prepare
from .features.windows import rolling_std, windows

KINDS = ("forward", "excess", "demeaned", "triple_barrier")


@dataclass(frozen=True)
class LabelSpec:
    kind: str = "forward"
    horizon: int = 5
    upper: float = 1.0          # triple barrier: multiples of trailing volatility over the horizon
    lower: float = 1.0
    vol_window: int = 21

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"label kind must be one of {KINDS}")
        if self.horizon < 1:
            raise ValueError("horizon must be at least 1 bar")
        if self.upper <= 0 or self.lower <= 0:
            raise ValueError("barriers must be positive")

    @property
    def name(self) -> str:
        if self.kind == "triple_barrier":
            return f"triple_barrier_{self.horizon}_{self.upper:g}_{self.lower:g}_{self.vol_window}"
        return f"{self.kind}_{self.horizon}"

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ one symbol


def forward_return(x: Inputs, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Return from the open after each bar to the open ``horizon`` bars later, and the exit's bar index.

    The label of bar ``i`` compounds the open-to-open returns of bars ``i+2 .. i+1+horizon``.
    """
    n = x.n
    ret = np.full(n, np.nan)
    exit_index = np.full(n, -1)
    sums = windows(x.lr_oo, horizon).sum(axis=1)       # sums[j] covers bars j-horizon+1 .. j
    i = np.arange(n - 1 - horizon) if n > 1 + horizon else np.arange(0)
    ret[i] = np.expm1(sums[i + 1 + horizon])
    exit_index[i] = i + 1 + horizon
    return ret, exit_index


def triple_barrier(x: Inputs, horizon: int, upper: float, lower: float, vol_window: int
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Label (+1, -1, or the sign at the horizon), realised return, and exit bar index.

    The barriers are ``upper`` and ``lower`` times the daily volatility of the last ``vol_window``
    returns (known at the decision) times ``sqrt(horizon)``, checked at each open after entry: the
    position is closed at the first open beyond a barrier, as a stop or profit-take would be.

    Bars without the whole horizon still ahead of them get no label, even where a barrier has
    already been hit: keeping only those would bias the end of the sample towards big moves.
    """
    n = x.n
    label = np.full(n, np.nan)
    ret = np.full(n, np.nan)
    exit_index = np.full(n, -1)
    if n <= 1 + horizon:
        return label, ret, exit_index

    sigma = rolling_std(x.lr, vol_window) * np.sqrt(horizon)
    future = windows(np.concatenate([x.lr_oo[2:], np.full(horizon, np.nan)]), horizon)
    # future row j ends at element j of the shifted series; row j + horizon - 1 starts at bar j + 2
    i = np.arange(n - 1 - horizon)
    paths = np.cumsum(future[i + horizon - 1], axis=1)   # path[i, k]: log return from open i+1 to open i+2+k
    up = paths >= (upper * sigma[i])[:, None]
    down = paths <= -(lower * sigma[i])[:, None]
    first_up = np.where(up.any(axis=1), up.argmax(axis=1), horizon)
    first_down = np.where(down.any(axis=1), down.argmax(axis=1), horizon)
    step = np.minimum(np.minimum(first_up, first_down), horizon - 1)

    lab = np.where(first_up < first_down, 1.0, np.where(first_down < first_up, -1.0, np.sign(paths[:, -1])))
    valid = np.isfinite(sigma[i]) & np.isfinite(paths[:, -1])
    rows = i[valid]
    label[rows] = lab[valid]
    ret[rows] = np.expm1(paths[valid, step[valid]])
    exit_index[rows] = rows + 2 + step[valid]
    return label, ret, exit_index


def uniqueness(entry: np.ndarray, exit_: np.ndarray, n: int) -> np.ndarray:
    """Average uniqueness of each label (Lopez de Prado, chapter 4).

    Label ``k`` is exposed to the returns of bars ``entry[k]+1 .. exit[k]``. On each bar, the
    concurrency is how many labels are exposed to it; a label's uniqueness is the average of
    ``1 / concurrency`` over its bars: 1 for a label that overlaps no other, 1/h for one of h
    labels that all cover the same bars.
    """
    first = entry + 1
    delta = np.zeros(n + 1)
    np.add.at(delta, first, 1)
    np.add.at(delta, exit_ + 1, -1)
    concurrency = np.cumsum(delta)[:n]
    inverse = np.where(concurrency > 0, 1 / np.maximum(concurrency, 1), 0.0)
    prefix = np.concatenate([[0.0], np.cumsum(inverse)])
    return (prefix[exit_ + 1] - prefix[first]) / (exit_ - first + 1)


# ------------------------------------------------------------------ panel


def make_labels(panel: pd.DataFrame, spec: LabelSpec, benchmark: str | None = None,
                universe: list[str] | None = None) -> pd.DataFrame:
    """Labels for every universe symbol, indexed by ``(date, symbol)``.

    Columns: ``label`` (what to predict), ``ret`` (the position's realised return), ``entry`` and
    ``t1`` (entry and exit dates), ``end`` (the end of the full horizon, at or after ``t1``), and
    ``bar``/``exit_bar`` (bar positions, for sample weights).
    """
    symbols = universe if universe is not None else [s for s in panel["symbol"].unique() if s != benchmark]
    frames = []
    for symbol, frame in panel[panel["symbol"].isin(symbols)].groupby("symbol", sort=True):
        x = prepare(frame)
        if spec.kind == "triple_barrier":
            label, ret, exit_bar = triple_barrier(x, spec.horizon, spec.upper, spec.lower, spec.vol_window)
        else:
            ret, exit_bar = forward_return(x, spec.horizon)
            label = ret.copy()
        has = exit_bar >= 0
        dates = x.dates.to_numpy("datetime64[ns]")
        entry = np.full(x.n, np.datetime64("NaT", "ns"))
        t1 = np.full(x.n, np.datetime64("NaT", "ns"))
        end = np.full(x.n, np.datetime64("NaT", "ns"))
        bars = np.arange(x.n)
        entry[has] = dates[np.minimum(bars[has] + 1, x.n - 1)]
        t1[has] = dates[exit_bar[has]]
        end[has] = dates[bars[has] + 1 + spec.horizon]
        frames.append(pd.DataFrame({
            "date": dates, "symbol": symbol, "label": label, "ret": ret, "entry": entry, "t1": t1, "end": end,
            "bar": bars, "exit_bar": exit_bar,
        }))
    if not frames:
        raise ValueError("no symbols to label")
    out = pd.concat(frames, ignore_index=True)

    if spec.kind == "excess":
        if benchmark is None:
            raise ValueError("excess labels need a benchmark")
        out["label"] = out["ret"] - _benchmark_return(panel[panel["symbol"] == benchmark], out["entry"], out["t1"])
    elif spec.kind == "demeaned":
        out["label"] = out["ret"] - out.groupby("date")["ret"].transform("mean")

    out.loc[out["exit_bar"] < 0, "label"] = np.nan
    return out.set_index(["date", "symbol"]).sort_index()


def _benchmark_return(bench: pd.DataFrame, entry: pd.Series, exit_: pd.Series) -> np.ndarray:
    """The benchmark's open-to-open total return between two dates (NaN if it has no bar on either)."""
    if bench.empty:
        return np.full(len(entry), np.nan)
    x = prepare(bench)
    level = pd.Series(np.concatenate([[0.0], np.nancumsum(x.lr_oo[1:])]), index=x.dates)
    start = level.reindex(pd.DatetimeIndex(entry)).to_numpy()
    end = level.reindex(pd.DatetimeIndex(exit_)).to_numpy()
    return np.expm1(end - start)
