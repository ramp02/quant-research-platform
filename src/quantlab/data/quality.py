"""Data-quality checks, written as SQL over the catalog.

Bad data is the most common reason a backtest looks too good. Each check returns rows of
``(symbol, date, check, detail)``; an empty report means every check passed.

==========================  ======================================================================
``ohlc_inconsistent``       high below open/close/low, or low above open/close/high
``non_positive_price``      a price of zero or less
``negative_volume``         volume below zero
``unexplained_jump``        an *adjusted* daily move beyond the threshold: usually a split the
                            source did not report, sometimes a real event worth knowing about
``dividend_exceeds_price``  a dividend at least as large as the previous close (cannot be right)
``duplicate_dividend``      two dividends closer together than a payout schedule allows: often
                            the same dividend listed twice by the vendor
``action_on_closed_day``    a split or dividend whose ex-date has no bar for that symbol
``missing_session``         a weekday on which most other symbols traded but this one has no bar,
                            within this symbol's own first and last date
``stale_price``             the same close with zero volume for several days in a row
==========================  ======================================================================
"""

from __future__ import annotations

import pandas as pd

from .catalog import Catalog

CHECKS = {
    "ohlc_inconsistent": """
        SELECT symbol, date, 'ohlc_inconsistent' AS check,
               format('O={} H={} L={} C={}', open, high, low, close) AS detail
        FROM bars
        WHERE high < greatest(open, close, low) OR low > least(open, close, high)
    """,
    "non_positive_price": """
        SELECT symbol, date, 'non_positive_price', format('O={} H={} L={} C={}', open, high, low, close)
        FROM bars WHERE least(open, high, low, close) <= 0
    """,
    "negative_volume": """
        SELECT symbol, date, 'negative_volume', format('volume={}', volume) FROM bars WHERE volume < 0
    """,
    "unexplained_jump": """
        SELECT symbol, date, 'unexplained_jump', format('adjusted move {:.1f}%', 100 * simple_return)
        FROM returns WHERE abs(simple_return) > $jump
    """,
    "dividend_exceeds_price": """
        SELECT d.symbol, d.date, 'dividend_exceeds_price',
               format('dividend {} vs previous close {}', d.value, b.close)
        FROM (SELECT * FROM actions WHERE kind = 'dividend') d
        ASOF JOIN bars b ON d.symbol = b.symbol AND d.date > b.date
        WHERE d.value >= b.close
    """,
    "duplicate_dividend": """
        SELECT symbol, date, 'duplicate_dividend',
               format('dividend {} only {} days after the previous one ({})', value,
                      date - prev_date, prev_value)
        FROM (
            SELECT symbol, date, value,
                   lag(date) OVER w AS prev_date, lag(value) OVER w AS prev_value
            FROM actions WHERE kind = 'dividend'
            WINDOW w AS (PARTITION BY symbol ORDER BY date)
        )
        WHERE date - prev_date < $dividend_gap_days
    """,
    "action_on_closed_day": """
        WITH spans AS (SELECT symbol, min(date) AS first, max(date) AS last FROM bars GROUP BY symbol)
        SELECT a.symbol, a.date, 'action_on_closed_day',
               format('{} {} has no bar on its ex-date', a.kind, a.value)
        FROM actions a JOIN spans s ON s.symbol = a.symbol AND a.date BETWEEN s.first AND s.last
        ANTI JOIN bars b ON b.symbol = a.symbol AND b.date = a.date
    """,
    "missing_session": """
        WITH symbols AS (SELECT count(DISTINCT symbol) AS n FROM bars),
        sessions AS (                       -- weekdays on which most symbols traded
            SELECT date FROM bars GROUP BY date
            HAVING count(*) >= $session_share * ((SELECT n FROM symbols) - 1)  -- share of the *other* symbols
        ),
        spans AS (SELECT symbol, min(date) AS first, max(date) AS last FROM bars GROUP BY symbol)
        SELECT sp.symbol, se.date, 'missing_session', 'most other symbols traded on this day'
        FROM spans sp JOIN sessions se ON se.date BETWEEN sp.first AND sp.last
        ANTI JOIN bars b ON b.symbol = sp.symbol AND b.date = se.date
        WHERE (SELECT n FROM symbols) >= 3
    """,
    "stale_price": """
        WITH flagged AS (
            SELECT symbol, date,
                   close = lag(close) OVER w AND volume = 0 AS stale
            FROM bars WINDOW w AS (PARTITION BY symbol ORDER BY date)
        ),
        runs AS (
            SELECT symbol, date, stale,
                   sum(CASE WHEN stale THEN 0 ELSE 1 END) OVER (PARTITION BY symbol ORDER BY date) AS run_id
            FROM flagged
        )
        SELECT symbol, max(date), 'stale_price', format('{} days unchanged with no volume', count(*))
        FROM runs WHERE stale GROUP BY symbol, run_id HAVING count(*) >= $stale_days
    """,
}


def report(catalog: Catalog, jump: float = 0.4, session_share: float = 0.8, stale_days: int = 5,
           dividend_gap_days: int = 20) -> pd.DataFrame:
    """Runs every check; one row per problem found, sorted by symbol and date."""
    params = {"jump": jump, "session_share": session_share, "stale_days": stale_days,
              "dividend_gap_days": dividend_gap_days}
    frames = []
    for query in CHECKS.values():
        used = {k: v for k, v in params.items() if f"${k}" in query}
        df = catalog.sql(query, used or None)
        df.columns = ["symbol", "date", "check", "detail"]
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["symbol", "date", "check"]).reset_index(drop=True)


def summary(issues: pd.DataFrame) -> pd.DataFrame:
    """Number of problems per check and symbol."""
    if issues.empty:
        return pd.DataFrame(columns=["check", "symbol", "count"])
    return issues.groupby(["check", "symbol"]).size().rename("count").reset_index()
