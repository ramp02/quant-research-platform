"""SQL over the Parquet store, with DuckDB.

Nothing is loaded or copied: DuckDB reads the Parquet files in place. The catalog defines

=============================  =================================================================
``bars_history``               every stored version of every bar (``symbol`` from the partition)
``actions_history``            every stored version of every corporate action
``bars_asof(ts)``              table macro: the bars exactly as they were known at time ``ts``
``actions_asof(ts)``           the same for corporate actions, with ``corrections`` applied
``vendor_actions_asof(ts)``    corporate actions exactly as the vendor reported them
``corrections``                reviewed fixes for vendor errors (``corrections.csv``, in git)
``adjusted_asof(ts)``          bars with split- and dividend-adjusted prices, as known at ``ts``
``panel_asof(ts)``             as-traded bars with each bar's split ratio and dividend (the input to
                               features and labels; an action counts on the first bar on or after
                               its ex-date)
``bars``, ``actions``,         the same four, as known now
``adjusted``, ``panel``
``returns``                    a holder's exact daily total return (simple and log), counting
                               split shares and dividend cash (see :mod:`quantlab.data.adjust`)
=============================  =================================================================

Adjustment in SQL (same definition as :mod:`quantlab.data.adjust`, and a test checks they agree):
an ``ASOF JOIN`` finds the close before each dividend's ex-date, the factors of all actions on one
ex-date are multiplied together, a window function turns them into a running product from the
latest date backwards, and a second ``ASOF JOIN`` gives every bar the product of all actions after it.

Example::

    with Catalog("data") as cat:
        cat.sql("SELECT symbol, avg(log_return) * 252 AS annual_return FROM returns GROUP BY symbol")
        cat.sql("SELECT * FROM bars_asof(TIMESTAMPTZ '2026-06-30 00:00:00+00') WHERE symbol = 'AAPL'")
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

FOREVER = "TIMESTAMPTZ '9999-12-31 00:00:00+00'"

_EMPTY_BARS = """
SELECT NULL::VARCHAR AS symbol, NULL::DATE AS date, NULL::DOUBLE AS open, NULL::DOUBLE AS high,
       NULL::DOUBLE AS low, NULL::DOUBLE AS close, NULL::BIGINT AS volume, NULL::BOOLEAN AS deleted,
       NULL::TIMESTAMPTZ AS ingested_at
WHERE false
"""

_EMPTY_ACTIONS = """
SELECT NULL::VARCHAR AS symbol, NULL::DATE AS date, NULL::VARCHAR AS kind, NULL::DOUBLE AS value,
       NULL::BOOLEAN AS deleted, NULL::TIMESTAMPTZ AS ingested_at
WHERE false
"""

_MACROS = f"""
CREATE OR REPLACE MACRO bars_asof(as_of) AS TABLE
    SELECT symbol, date, open, high, low, close, volume, ingested_at
    FROM bars_history
    WHERE ingested_at <= as_of
    QUALIFY row_number() OVER (PARTITION BY symbol, date ORDER BY ingested_at DESC) = 1
        AND NOT deleted;

CREATE OR REPLACE MACRO vendor_actions_asof(as_of) AS TABLE
    SELECT symbol, date, kind, value, ingested_at
    FROM actions_history
    WHERE ingested_at <= as_of
    QUALIFY row_number() OVER (PARTITION BY symbol, date, kind ORDER BY ingested_at DESC) = 1
        AND NOT deleted;

-- vendor actions with the reviewed corrections applied on top (a correction with no value removes one)
CREATE OR REPLACE MACRO actions_asof(as_of) AS TABLE
    SELECT v.* FROM vendor_actions_asof(as_of) v
    ANTI JOIN corrections c ON c.symbol = v.symbol AND c.date = v.date AND c.kind = v.kind
    UNION ALL
    SELECT symbol, date, kind, value, NULL::TIMESTAMPTZ FROM corrections WHERE value IS NOT NULL;

CREATE OR REPLACE MACRO adjusted_asof(as_of) AS TABLE
    WITH b AS (SELECT * FROM bars_asof(as_of)),
    a AS (SELECT * FROM actions_asof(as_of)),
    split_day AS (                      -- all splits going ex on one day, multiplied
        SELECT symbol, date, product(value) AS ratio FROM a WHERE kind = 'split' GROUP BY ALL
    ),
    dividend_factors AS (               -- 1 - D / (close before the ex-date, on the post-split basis)
        SELECT d.symbol, d.date,
               1 - d.value / (prev.close / coalesce(s.ratio, 1)) AS factor
        FROM (SELECT * FROM a WHERE kind = 'dividend') d
        ASOF JOIN b prev ON d.symbol = prev.symbol AND d.date > prev.date
        LEFT JOIN split_day s ON s.symbol = d.symbol AND s.date = d.date
    ),
    day_factors AS (                    -- every action on one ex-date, multiplied
        SELECT symbol, date,
               exp(sum(ln(factor))) AS factor,
               exp(sum(ln(split_ratio))) AS split_ratio
        FROM (
            SELECT symbol, date, 1 / ratio AS factor, ratio AS split_ratio FROM split_day
            UNION ALL
            SELECT symbol, date, factor, 1.0 FROM dividend_factors WHERE factor > 0
        )
        GROUP BY ALL
    ),
    suffix AS (                         -- product of this ex-date's factor and every later one
        SELECT symbol, date,
               exp(sum(ln(factor)) OVER w) AS total_factor,
               exp(sum(ln(split_ratio)) OVER w) AS split_product
        FROM day_factors
        WINDOW w AS (PARTITION BY symbol ORDER BY date DESC ROWS UNBOUNDED PRECEDING)
    )
    SELECT b.symbol, b.date, b.open, b.high, b.low, b.close, b.volume,
           b.open * coalesce(f.total_factor, 1) AS adj_open,
           b.high * coalesce(f.total_factor, 1) AS adj_high,
           b.low * coalesce(f.total_factor, 1) AS adj_low,
           b.close * coalesce(f.total_factor, 1) AS adj_close,
           b.volume * coalesce(f.split_product, 1) AS adj_volume,
           coalesce(f.total_factor, 1) AS adj_factor
    FROM b
    ASOF LEFT JOIN suffix f ON b.symbol = f.symbol AND b.date < f.date;

-- each bar's corporate actions: an action counts on the first bar on or after its ex-date
-- (actions dated before a symbol's first stored bar are left out: they have nothing to act on)
CREATE OR REPLACE MACRO bar_events_asof(as_of) AS TABLE
    WITH b AS (SELECT symbol, date FROM bars_asof(as_of)),
    firsts AS (SELECT symbol, min(date) AS first FROM b GROUP BY symbol),
    known AS (
        SELECT x.symbol, x.date, x.kind, x.value
        FROM actions_asof(as_of) x JOIN firsts f ON f.symbol = x.symbol AND x.date >= f.first
    ),
    on_bar AS (
        SELECT b.symbol, b.date, k.kind, k.value
        FROM known k ASOF JOIN b ON k.symbol = b.symbol AND k.date <= b.date
    )
    SELECT symbol, date,
           coalesce(product(value) FILTER (WHERE kind = 'split'), 1) AS split_ratio,
           coalesce(sum(value) FILTER (WHERE kind = 'dividend'), 0) AS dividend
    FROM on_bar GROUP BY ALL;

-- as-traded bars with each bar's split ratio and dividend: everything the features and labels need
CREATE OR REPLACE MACRO panel_asof(as_of) AS TABLE
    SELECT b.symbol, b.date, b.open, b.high, b.low, b.close, b.volume,
           coalesce(e.split_ratio, 1.0) AS split_ratio, coalesce(e.dividend, 0.0) AS dividend
    FROM bars_asof(as_of) b
    LEFT JOIN bar_events_asof(as_of) e ON e.symbol = b.symbol AND e.date = b.date;

CREATE OR REPLACE VIEW bars AS SELECT * FROM bars_asof({FOREVER});
CREATE OR REPLACE VIEW actions AS SELECT * FROM actions_asof({FOREVER});
CREATE OR REPLACE VIEW adjusted AS SELECT * FROM adjusted_asof({FOREVER});
CREATE OR REPLACE VIEW panel AS SELECT * FROM panel_asof({FOREVER});
CREATE OR REPLACE VIEW returns AS
    WITH r AS (                         -- a holder's exact total return: s * (C_t + D) / C_(t-1)
        SELECT symbol, date,
               split_ratio * (close + dividend)
                   / lag(close) OVER (PARTITION BY symbol ORDER BY date) - 1 AS simple_return
        FROM panel
    )
    SELECT r.symbol, r.date, x.adj_close, r.simple_return, ln(1 + r.simple_return) AS log_return
    FROM r JOIN adjusted x ON x.symbol = r.symbol AND x.date = r.date;
"""


#: Reviewed fixes for vendor errors in corporate actions, kept in version control.
DEFAULT_CORRECTIONS = Path(__file__).with_name("corrections.csv")


def load_corrections(path: Path | None) -> pd.DataFrame:
    columns = ["symbol", "date", "kind", "value", "reason"]
    if path is None or not Path(path).exists():
        return pd.DataFrame({c: pd.Series(dtype="float64" if c == "value" else "object") for c in columns})
    df = pd.read_csv(path, comment="#", dtype={"symbol": str, "kind": str, "reason": str})
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["value"] = pd.to_numeric(df["value"])
    return df[columns]


class Catalog:
    def __init__(self, root: str | Path, database: str = ":memory:",
                 corrections: str | Path | None = DEFAULT_CORRECTIONS):
        self.root = Path(root)
        self.corrections = Path(corrections) if corrections else None
        self.con = duckdb.connect(database)
        self.con.execute("SET TimeZone = 'UTC'")
        self.refresh()

    def refresh(self) -> None:
        """(Re)creates the views; call after the first ingest into an empty store."""
        for table, empty in (("bars", _EMPTY_BARS), ("actions", _EMPTY_ACTIONS)):
            files = list((self.root / table).glob("symbol=*/*.parquet"))
            if files:
                glob = (self.root / table).as_posix() + "/*/*.parquet"
                source = f"SELECT * FROM read_parquet('{glob}', hive_partitioning = true, hive_types = {{'symbol': VARCHAR}})"
            else:
                source = empty
            self.con.execute(f"CREATE OR REPLACE VIEW {table}_history AS {source}")
        corrections = load_corrections(self.corrections)
        self.con.register("corrections_df", corrections)
        self.con.execute("""
            CREATE OR REPLACE TABLE corrections AS
            SELECT symbol::VARCHAR AS symbol, date::DATE AS date, kind::VARCHAR AS kind,
                   value::DOUBLE AS value, reason::VARCHAR AS reason
            FROM corrections_df
        """)
        self.con.unregister("corrections_df")
        self.con.execute(_MACROS)

    def sql(self, query: str, params: list | dict | None = None) -> pd.DataFrame:
        return self.con.execute(query, params).df()

    def prices(self, symbols: list[str] | None = None, start: str | None = None, end: str | None = None,
               column: str = "adj_close", as_of: str | pd.Timestamp | None = None) -> pd.DataFrame:
        """A date x symbol table of one column (adjusted close by default)."""
        allowed = {"open", "high", "low", "close", "volume", "adj_open", "adj_high", "adj_low",
                   "adj_close", "adj_volume"}
        if column not in allowed:
            raise ValueError(f"column must be one of {sorted(allowed)}")
        source = "adjusted" if as_of is None else "adjusted_asof(?::TIMESTAMPTZ)"
        params: list = [] if as_of is None else [pd.Timestamp(as_of).isoformat()]
        where = []
        if symbols:
            where.append(f"symbol IN ({', '.join('?' for _ in symbols)})")
            params += list(symbols)
        if start:
            where.append("date >= ?::DATE")
            params.append(start)
        if end:
            where.append("date <= ?::DATE")
            params.append(end)
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        long = self.sql(f"SELECT date, symbol, {column} AS value FROM {source} {clause}", params)
        wide = long.pivot(index="date", columns="symbol", values="value").sort_index()
        wide.index = pd.to_datetime(wide.index)
        wide.columns.name = None
        return wide

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> "Catalog":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
