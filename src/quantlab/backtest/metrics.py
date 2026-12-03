"""Performance statistics, and how far to believe them.

A Sharpe ratio estimated from a few years of noisy returns is itself noisy, and the best of many
strategies tried is biased upwards even when none of them works.

* The **probabilistic Sharpe ratio** (Bailey and Lopez de Prado, 2012) is the probability that the
  true Sharpe ratio is above a threshold, given the sample length and the returns' skewness and
  fat tails (negative skew and fat tails make a Sharpe ratio less trustworthy).
* The **deflated Sharpe ratio** (2014) sets that threshold to the Sharpe ratio the best of ``N``
  worthless strategies would reach by luck, from the variance of the Sharpe ratios of all ``N``
  strategies tried. Above 0.95 is the usual bar.

Both work on per-session (not annualised) Sharpe ratios, as the papers do.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

PERIODS = 252
EULER_GAMMA = 0.5772156649015329
_NORMAL = NormalDist()


def _clean(returns) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    return r[np.isfinite(r)]


def sharpe_ratio(returns, periods: int = 1) -> float:
    """Mean over standard deviation, times ``sqrt(periods)`` (252 to annualise daily returns)."""
    r = _clean(returns)
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    return float(r.mean() / sd * math.sqrt(periods)) if sd > 0 else math.nan


def sortino_ratio(returns, periods: int = PERIODS) -> float:
    r = _clean(returns)
    downside = math.sqrt(float(np.mean(np.minimum(r, 0) ** 2))) if len(r) else 0.0
    return float(r.mean() / downside * math.sqrt(periods)) if downside > 0 else math.nan


def skew_kurtosis(returns) -> tuple[float, float]:
    """Skewness and kurtosis (3 for a normal distribution, not excess kurtosis)."""
    r = _clean(returns)
    d = r - r.mean()
    var = float(np.mean(d ** 2))
    if var == 0:
        return math.nan, math.nan
    return float(np.mean(d ** 3) / var ** 1.5), float(np.mean(d ** 4) / var ** 2)


def drawdowns(equity: pd.Series) -> pd.Series:
    """How far below its running peak the equity is at each point (0 at a new high)."""
    return equity / equity.cummax() - 1


def longest_drawdown(equity: pd.Series) -> int:
    """Calendar days from a peak until equity is back to it: the longest wait to recover (counted
    to the end for a drawdown that has not recovered)."""
    longest, peak, peak_date, underwater = 0, -math.inf, equity.index[0], False
    for date, value in equity.items():
        if value >= peak:
            if underwater:
                longest = max(longest, (date - peak_date).days)
            peak, peak_date, underwater = value, date, False
        else:
            underwater = True
            longest = max(longest, (date - peak_date).days)
    return longest


def cagr(equity: pd.Series) -> float:
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1) if years > 0 else math.nan


def probabilistic_sharpe(returns, threshold: float = 0.0) -> float:
    """Probability that the true per-session Sharpe ratio exceeds ``threshold``."""
    r = _clean(returns)
    sr = sharpe_ratio(r)
    if len(r) < 3 or math.isnan(sr):
        return math.nan
    skew, kurt = skew_kurtosis(r)
    variance = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    return _NORMAL.cdf((sr - threshold) * math.sqrt(len(r) - 1) / math.sqrt(variance))


def expected_max_sharpe(trials: int, variance: float) -> float:
    """Expected highest per-session Sharpe ratio among ``trials`` strategies whose true Sharpe ratio
    is zero, when their estimates have this variance (extreme value theory)."""
    if trials <= 1:
        return 0.0
    return math.sqrt(variance) * ((1 - EULER_GAMMA) * _NORMAL.inv_cdf(1 - 1 / trials)
                                  + EULER_GAMMA * _NORMAL.inv_cdf(1 - 1 / (trials * math.e)))


def deflated_sharpe(returns, trial_sharpes) -> float:
    """Probabilistic Sharpe ratio against the best Sharpe ratio expected from luck, given every
    trial's per-session Sharpe ratio (this strategy's included)."""
    trials = _clean(trial_sharpes)
    variance = float(trials.var(ddof=1)) if len(trials) > 1 else 0.0
    return probabilistic_sharpe(returns, expected_max_sharpe(len(trials), variance))


def alpha_beta(returns: pd.Series, benchmark: pd.Series, periods: int = PERIODS) -> tuple[float, float]:
    """Annualised alpha and beta from regressing returns on the benchmark's over common dates."""
    both = pd.concat([returns, benchmark], axis=1, join="inner").dropna()
    if len(both) < 3:
        return math.nan, math.nan
    y, x = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
    beta = float(np.cov(y, x, ddof=1)[0, 1] / x.var(ddof=1))
    return float((y.mean() - beta * x.mean()) * periods), beta


COST_COLUMNS = ["commission", "spread", "impact", "borrow"]


def daily_returns(daily: pd.DataFrame) -> pd.Series:
    """Session returns after every cost, from a backtest's daily records."""
    equity = daily["equity"]
    return (equity / equity.shift() - 1).iloc[1:]


def returns_before_costs(daily: pd.DataFrame) -> pd.Series:
    """What the session returns would have been with the session's costs given back."""
    equity = daily["equity"]
    costs = daily[COST_COLUMNS].sum(axis=1)
    return ((equity.diff() + costs) / equity.shift()).iloc[1:]


def summarize(daily: pd.DataFrame, benchmark: pd.Series | None = None, periods: int = PERIODS) -> dict:
    """The headline numbers for one backtest's daily records (net of costs unless named otherwise)."""
    equity = daily["equity"]
    returns = daily_returns(daily)
    costs = daily[COST_COLUMNS].sum(axis=1)
    gross = returns_before_costs(daily)
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    average = float(equity.mean())
    skew, kurt = skew_kurtosis(returns)
    out = {
        "start": equity.index[0].date().isoformat(),
        "end": equity.index[-1].date().isoformat(),
        "years": years,
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "cagr": cagr(equity),
        "volatility": float(returns.std(ddof=1) * math.sqrt(periods)),
        "sharpe": sharpe_ratio(returns, periods),
        "sharpe_before_costs": sharpe_ratio(gross, periods),
        "sortino": sortino_ratio(returns, periods),
        "max_drawdown": float(drawdowns(equity).min()),
        "longest_drawdown_days": longest_drawdown(equity),
        "turnover": float(daily["traded"].sum() / 2 / average / years) if years > 0 else math.nan,
        "costs_per_year": float(costs.sum() / average / years) if years > 0 else math.nan,
        "probabilistic_sharpe": probabilistic_sharpe(returns),
        "skew": skew,
        "kurtosis": kurt,
        "positive_days": float((returns > 0).mean()),
    }
    out["calmar"] = out["cagr"] / abs(out["max_drawdown"]) if out["max_drawdown"] < 0 else math.nan
    if benchmark is not None:
        out["alpha"], out["beta"] = alpha_beta(returns, benchmark, periods)
    return out
