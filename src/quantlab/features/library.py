"""The default feature library: daily features from prices, volumes and the benchmark.

Every feature is a fixed-window function of the causal per-bar quantities in
:mod:`quantlab.features.inputs`. None uses adjusted price levels, none uses an exponentially weighted
average (infinite memory would make the live buffer approximate), and each declares the exact
number of bars it reads.

Groups: momentum and trend, mean reversion, volatility and tail risk, liquidity, overnight versus
intraday, market-relative, calendar, and cross-sectional ranks.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from .inputs import Inputs
from .registry import CrossSectional, Feature, FeatureSet
from .windows import lag, log_path, rolling_max, rolling_mean, rolling_std, rolling_sum, windows

ANNUAL = np.sqrt(252)


# ------------------------------------------------------------------ momentum and trend

def total_return(x: Inputs, days: int) -> np.ndarray:
    """Compounded total return over the last ``days`` bars."""
    return np.expm1(rolling_sum(x.lr, days))


def momentum_skip(x: Inputs, days: int, skip: int) -> np.ndarray:
    """Return from ``days`` bars ago to ``skip`` bars ago: the classic 12-1 momentum skips the
    last month, where short-term reversal works against it."""
    return np.expm1(lag(rolling_sum(x.lr, days - skip), skip))


def distance_from_high(x: Inputs, closes: int) -> np.ndarray:
    """Log distance below the highest close of the window (0 = at the high)."""
    p = log_path(x.lr, closes)
    return p[:, -1] - p.max(axis=1)


def distance_from_low(x: Inputs, closes: int) -> np.ndarray:
    p = log_path(x.lr, closes)
    return p[:, -1] - p.min(axis=1)


def moving_average_gap(x: Inputs, closes: int) -> np.ndarray:
    """Log of price over its simple moving average."""
    p = log_path(x.lr, closes)
    return -np.log(np.mean(np.exp(p - p[:, -1:]), axis=1))


def moving_average_cross(x: Inputs, fast: int, slow: int) -> np.ndarray:
    """Log of the fast moving average over the slow one (a trend signal)."""
    p = np.exp(log_path(x.lr, slow))
    return np.log(p[:, -fast:].mean(axis=1) / p.mean(axis=1))


# ------------------------------------------------------------------ mean reversion

def price_zscore(x: Inputs, closes: int) -> np.ndarray:
    """How many standard deviations the price is from its recent mean (Bollinger-style)."""
    p = log_path(x.lr, closes)
    return (p[:, -1] - p.mean(axis=1)) / p.std(axis=1, ddof=1)


def rsi(x: Inputs, days: int) -> np.ndarray:
    """Relative strength index with simple averages (Cutler's RSI): 100 * gains / (gains + losses).
    Wilder's original uses an exponential average, whose infinite memory would not fit a buffer."""
    w = windows(x.lr, days)
    up = np.clip(w, 0, None).mean(axis=1)
    down = np.clip(-w, 0, None).mean(axis=1)
    out = 100 * up / (up + down)
    out[(up + down) == 0] = 50.0
    return out


# ------------------------------------------------------------------ volatility and tail risk

def volatility(x: Inputs, days: int) -> np.ndarray:
    """Annualised standard deviation of daily log returns."""
    return rolling_std(x.lr, days) * ANNUAL


def volatility_ratio(x: Inputs, short: int, long: int) -> np.ndarray:
    """Short-term over long-term volatility: above 1 means volatility is rising."""
    return rolling_std(x.lr, short) / rolling_std(x.lr, long)


def parkinson(x: Inputs, days: int) -> np.ndarray:
    """Parkinson volatility from daily high-low ranges: about 5 times more efficient than closes."""
    return np.sqrt(rolling_mean(x.hl ** 2, days) / (4 * np.log(2))) * ANNUAL


def downside_volatility(x: Inputs, days: int) -> np.ndarray:
    return np.sqrt(rolling_mean(np.minimum(x.lr, 0) ** 2, days)) * ANNUAL


def _moments(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = w - w.mean(axis=1, keepdims=True)
    var = (d ** 2).mean(axis=1)
    var[var == 0] = np.nan
    return (d ** 3).mean(axis=1) / var ** 1.5, (d ** 4).mean(axis=1) / var ** 2 - 3


def skewness(x: Inputs, days: int) -> np.ndarray:
    return _moments(windows(x.lr, days))[0]


def excess_kurtosis(x: Inputs, days: int) -> np.ndarray:
    return _moments(windows(x.lr, days))[1]


def max_return(x: Inputs, days: int) -> np.ndarray:
    """Largest daily return in the window ("lottery" stocks tend to underperform)."""
    return np.expm1(rolling_max(x.lr, days))


# ------------------------------------------------------------------ liquidity

def log_dollar_volume(x: Inputs, days: int) -> np.ndarray:
    return np.log(rolling_mean(x.dv, days))


def volume_ratio(x: Inputs, short: int, long: int) -> np.ndarray:
    """Log of recent over normal dollar volume: unusual activity."""
    return np.log(rolling_mean(x.dv, short) / rolling_mean(x.dv, long))


def amihud(x: Inputs, days: int) -> np.ndarray:
    """Amihud illiquidity: average absolute return per billion dollars traded."""
    return rolling_mean(np.abs(x.r_cc) / x.dv, days) * 1e9


# ------------------------------------------------------------------ overnight versus intraday

def overnight_mean(x: Inputs, days: int) -> np.ndarray:
    return rolling_mean(x.r_on, days)


def intraday_mean(x: Inputs, days: int) -> np.ndarray:
    return rolling_mean(x.r_id, days)


def last_gap(x: Inputs) -> np.ndarray:
    return x.r_on.copy()


def last_return(x: Inputs) -> np.ndarray:
    return x.r_cc.copy()


# ------------------------------------------------------------------ market-relative

def _market_windows(x: Inputs, days: int) -> tuple[np.ndarray, np.ndarray]:
    s = windows(x.lr, days)
    m = windows(x.mkt_lr, days)
    return s - s.mean(axis=1, keepdims=True), m - m.mean(axis=1, keepdims=True)


def beta(x: Inputs, days: int) -> np.ndarray:
    s, m = _market_windows(x, days)
    return (s * m).mean(axis=1) / (m * m).mean(axis=1)


def correlation(x: Inputs, days: int) -> np.ndarray:
    s, m = _market_windows(x, days)
    return (s * m).mean(axis=1) / np.sqrt((s * s).mean(axis=1) * (m * m).mean(axis=1))


def idiosyncratic_volatility(x: Inputs, days: int) -> np.ndarray:
    """Volatility of the part of the return the market does not explain."""
    s, m = _market_windows(x, days)
    b = (s * m).mean(axis=1) / (m * m).mean(axis=1)
    residual = s - b[:, None] * m
    return np.sqrt((residual ** 2).sum(axis=1) / (days - 2)) * ANNUAL


def relative_return(x: Inputs, days: int) -> np.ndarray:
    """Log return over the window minus the market's."""
    return rolling_sum(x.lr - x.mkt_lr, days)


# ------------------------------------------------------------------ calendar

def day_of_week(x: Inputs) -> np.ndarray:
    return x.dates.day_of_week.to_numpy(float)


def month(x: Inputs) -> np.ndarray:
    return x.dates.month.to_numpy(float)


def days_to_month_end(x: Inputs) -> np.ndarray:
    """Calendar days to the end of the month (turn-of-the-month effect). Calendar days, not trading
    days: counting the remaining *bars* of the month would need bars from the future."""
    return (x.dates.days_in_month - x.dates.day).to_numpy(float)


# ------------------------------------------------------------------ the default set

def _f(name, fn, lookback, group, description, market=False, **params) -> Feature:
    bound = partial(fn, **params) if params else fn
    return Feature(name, bound, lookback, group, description, tuple(sorted(params.items())), market)


def default_features() -> FeatureSet:
    features = [
        # lookbacks: a return needs the previous close, so n returns read n + 1 bars
        _f("ret_1", last_return, 2, "momentum", "Last day's total return"),
        _f("ret_5", total_return, 6, "momentum", "5-day total return (short-term reversal)", days=5),
        _f("ret_21", total_return, 22, "momentum", "1-month total return", days=21),
        _f("ret_63", total_return, 64, "momentum", "3-month total return", days=63),
        _f("mom_12_1", momentum_skip, 253, "momentum", "12-month return skipping the last month",
           days=252, skip=21),
        _f("dist_high_252", distance_from_high, 252, "trend", "Log distance below the 52-week high",
           closes=252),
        _f("dist_low_252", distance_from_low, 252, "trend", "Log distance above the 52-week low", closes=252),
        _f("ma_gap_50", moving_average_gap, 50, "trend", "Log price over its 50-day average", closes=50),
        _f("ma_cross_50_200", moving_average_cross, 200, "trend", "Log 50-day over 200-day average",
           fast=50, slow=200),
        _f("zscore_20", price_zscore, 20, "mean reversion", "Price z-score over 20 days", closes=20),
        _f("rsi_14", rsi, 15, "mean reversion", "14-day relative strength index", days=14),
        _f("vol_21", volatility, 22, "volatility", "1-month realised volatility, annualised", days=21),
        _f("vol_63", volatility, 64, "volatility", "3-month realised volatility, annualised", days=63),
        _f("vol_ratio_21_63", volatility_ratio, 64, "volatility", "1-month over 3-month volatility",
           short=21, long=63),
        _f("parkinson_21", parkinson, 21, "volatility", "1-month high-low (Parkinson) volatility", days=21),
        _f("downside_vol_63", downside_volatility, 64, "volatility", "3-month downside volatility", days=63),
        _f("skew_63", skewness, 64, "tail risk", "3-month skewness of daily returns", days=63),
        _f("kurt_63", excess_kurtosis, 64, "tail risk", "3-month excess kurtosis", days=63),
        _f("max_ret_21", max_return, 22, "tail risk", "Largest daily return in a month", days=21),
        _f("log_dollar_volume_21", log_dollar_volume, 21, "liquidity", "Log average dollar volume, 1 month",
           days=21),
        _f("volume_ratio_5_63", volume_ratio, 63, "liquidity", "Log 1-week over 3-month dollar volume",
           short=5, long=63),
        _f("amihud_21", amihud, 22, "liquidity", "Amihud illiquidity, 1 month", days=21),
        _f("overnight_21", overnight_mean, 22, "overnight", "Average overnight return, 1 month", days=21),
        _f("intraday_21", intraday_mean, 21, "overnight", "Average open-to-close return, 1 month", days=21),
        _f("gap_1", last_gap, 2, "overnight", "Last overnight gap"),
        _f("beta_63", beta, 64, "market", "3-month beta to the benchmark", market=True, days=63),
        _f("corr_63", correlation, 64, "market", "3-month correlation with the benchmark", market=True, days=63),
        _f("idio_vol_63", idiosyncratic_volatility, 64, "market", "3-month idiosyncratic volatility",
           market=True, days=63),
        _f("rel_ret_21", relative_return, 22, "market", "1-month log return minus the benchmark's",
           market=True, days=21),
        _f("day_of_week", day_of_week, 1, "calendar", "Monday = 0"),
        _f("month", month, 1, "calendar", "1 to 12"),
        _f("days_to_month_end", days_to_month_end, 1, "calendar", "Calendar days left in the month"),
    ]
    ranked = ["ret_5", "ret_21", "mom_12_1", "dist_high_252", "vol_63", "amihud_21", "beta_63"]
    return FeatureSet(features, [CrossSectional(name) for name in ranked], name="daily-v1")
