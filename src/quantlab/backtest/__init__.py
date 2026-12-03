"""Stage 3: an event-driven backtester with realistic costs, and statistics that say how far to
trust what it reports."""

from .costs import CostModel
from .engine import Backtest, Result, sweep
from .feed import DataFeed, Signals
from .metrics import (deflated_sharpe, expected_max_sharpe, probabilistic_sharpe, sharpe_ratio,
                      summarize)
from .strategy import BuyAndHold, Context, EqualWeight, RankStrategy, Strategy

__all__ = [
    "Backtest", "BuyAndHold", "Context", "CostModel", "DataFeed", "EqualWeight", "RankStrategy",
    "Result", "Signals", "Strategy", "deflated_sharpe", "expected_max_sharpe",
    "probabilistic_sharpe", "sharpe_ratio", "summarize", "sweep",
]
