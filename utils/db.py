"""
utils/db.py
Initialises DuckDB from the 6 Instacart CSV files and exposes run_query().
"""

import os
import duckdb
import pandas as pd
from typing import Tuple, Optional


REQUIRED_FILES = [
    "orders.csv",
    "products.csv",
    "aisles.csv",
    "departments.csv",
    "order_products__prior.csv",
    "order_products__train.csv",
]

# Some Kaggle downloads use single-underscore names — map both variants
FILE_ALIASES = {
    "order_products_prior.csv":  "order_products__prior.csv",
    "order_products_train.csv":  "order_products__train.csv",
}


def _resolve_path(data_dir: str, filename: str) -> str:
    """Return the actual file path, trying aliases if the canonical name is missing."""
    primary = os.path.join(data_dir, filename)
    if os.path.exists(primary):
        return primary
    # Try alias (single underscore)
    alias = filename.replace("__", "_")
    alt = os.path.join(data_dir, alias)
    if os.path.exists(alt):
        return alt
    raise FileNotFoundError(
        f"Cannot find '{filename}' or '{alias}' in {data_dir}"
    )


def init_database(data_dir: str) -> Tuple[duckdb.DuckDBPyConnection, dict]:
    """
    Load all 6 CSVs into an in-memory DuckDB, create the unified view,
    and return (connection, stats_dict).
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    con = duckdb.connect(database=":memory:")

    # ── Load tables ───────────────────────────────────────────
    tables = {
        "orders":                "orders.csv",
        "products":              "products.csv",
        "aisles":                "aisles.csv",
        "departments":           "departments.csv",
        "order_products_prior":  "order_products__prior.csv",
        "order_products_train":  "order_products__train.csv",
    }

    for table_name, filename in tables.items():
        path = _resolve_path(data_dir, filename)
        con.execute(
            f"CREATE TABLE {table_name} AS SELECT * FROM read_csv_auto('{path}')"
        )

    # ── Unified view ──────────────────────────────────────────
    con.execute("""
        CREATE VIEW order_products_all AS
        SELECT *, 'prior' AS eval_set FROM order_products_prior
        UNION ALL
        SELECT *, 'train' AS eval_set FROM order_products_train
    """)

    # ── Stats for sidebar ─────────────────────────────────────
    stats = {}
    stats["Orders"]   = f"{con.execute('SELECT COUNT(*) FROM orders').fetchone()[0]:,}"
    stats["Products"] = f"{con.execute('SELECT COUNT(*) FROM products').fetchone()[0]:,}"
    stats["OP rows"]  = f"{con.execute('SELECT COUNT(*) FROM order_products_all').fetchone()[0]:,}"
    stats["Users"]    = f"{con.execute('SELECT COUNT(DISTINCT user_id) FROM orders').fetchone()[0]:,}"
    stats["Depts"]    = f"{con.execute('SELECT COUNT(*) FROM departments').fetchone()[0]:,}"
    stats["Aisles"]   = f"{con.execute('SELECT COUNT(*) FROM aisles').fetchone()[0]:,}"

    return con, stats


def run_query(
    con: duckdb.DuckDBPyConnection,
    sql: str,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Execute SQL and return (DataFrame, None) on success,
    or (None, error_string) on failure.
    """
    try:
        df = con.execute(sql).df()
        return df, None
    except Exception as e:
        return None, str(e)
