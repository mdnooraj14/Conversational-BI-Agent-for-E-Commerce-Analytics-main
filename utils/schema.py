"""
utils/schema.py
Generates a structured schema context string from the live DuckDB connection.
This string is fed to the RAG pipeline for chunking and indexing.

Enrichments over the original:
  - Column cardinality hints (COUNT DISTINCT) for low-cardinality columns
  - NULL percentage for nullable columns (sampled from first 50k rows)
  - Min / max value hints for integer columns
  - Data-type summary counts per table
  - Explicit foreign-key relationship annotations per column
  - Dataset-level summary stats (total tables, total columns)
"""

import duckdb


# ── Foreign-key relationships (hand-curated, matches Instacart schema) ────────
_FK_MAP = {
    "orders": {
        "user_id": "→ users (implicit, no users table)",
    },
    "order_products_prior": {
        "order_id":   "→ orders.order_id",
        "product_id": "→ products.product_id",
    },
    "order_products_train": {
        "order_id":   "→ orders.order_id",
        "product_id": "→ products.product_id",
    },
    "products": {
        "aisle_id":      "→ aisles.aisle_id",
        "department_id": "→ departments.department_id",
    },
    "aisles": {},
    "departments": {},
}

# Columns whose distinct values are worth surfacing (low-cardinality booleans / flags)
_LOW_CARD_COLS = {
    "reordered", "eval_set", "order_dow",
}

# Integer columns where min/max is informative
_RANGE_COLS = {
    "order_hour_of_day", "order_number", "days_since_prior_order",
    "add_to_cart_order",
}


def _safe_fetch(con, sql, default=None):
    """Execute a query and return the first cell; return default on any error."""
    try:
        row = con.execute(sql).fetchone()
        return row[0] if row else default
    except Exception:
        return default


def get_schema_context(con: duckdb.DuckDBPyConnection) -> str:
    """
    Introspects all tables in the DuckDB connection and returns a formatted
    schema description string suitable for LLM context injection.

    Includes enriched metadata: FK hints, null %, value ranges, cardinality.
    """
    tables = [
        "orders",
        "products",
        "aisles",
        "departments",
        "order_products_prior",
        "order_products_train",
    ]

    lines = []
    lines.append("DATABASE SCHEMA — Instacart Market Basket Analysis")
    lines.append("=" * 60)

    total_cols = 0

    for table in tables:
        try:
            cols = con.execute(f"PRAGMA table_info({table})").fetchdf()
        except Exception:
            continue

        lines.append(f"\nTABLE {table}")
        lines.append("-" * 40)

        # Row count
        n_rows = _safe_fetch(con, f"SELECT COUNT(*) FROM {table}", 0)
        lines.append(f"  -- {n_rows:,} rows")

        total_cols += len(cols)
        fk_hints = _FK_MAP.get(table, {})

        for _, row in cols.iterrows():
            col_name  = row["name"]
            col_type  = row["type"]
            nullable  = "" if row.get("notnull", 0) else " (nullable)"
            pk        = " [PK]" if row.get("pk", 0) else ""
            fk        = f"  {fk_hints[col_name]}" if col_name in fk_hints else ""

            base_line = f"  {col_name}  {col_type}{nullable}{pk}{fk}"
            lines.append(base_line)

            # NULL percentage for nullable columns (sample 50k rows)
            if nullable and n_rows and n_rows > 0:
                sample = min(n_rows, 50_000)
                null_pct = _safe_fetch(
                    con,
                    f"SELECT ROUND(100.0 * SUM(CASE WHEN {col_name} IS NULL THEN 1 ELSE 0 END) "
                    f"/ COUNT(*), 1) FROM (SELECT {col_name} FROM {table} LIMIT {sample})",
                    None,
                )
                if null_pct is not None:
                    lines.append(f"      [null %: {null_pct}%]")

            # Value range for numeric/integer range columns
            if col_name in _RANGE_COLS:
                mn = _safe_fetch(con, f"SELECT MIN({col_name}) FROM {table}", None)
                mx = _safe_fetch(con, f"SELECT MAX({col_name}) FROM {table}", None)
                if mn is not None and mx is not None:
                    lines.append(f"      [range: {mn} – {mx}]")

            # Cardinality hint for low-cardinality flag columns
            if col_name in _LOW_CARD_COLS:
                card = _safe_fetch(
                    con,
                    f"SELECT COUNT(DISTINCT {col_name}) FROM {table}",
                    None,
                )
                if card is not None and card <= 20:
                    vals_rows = con.execute(
                        f"SELECT DISTINCT {col_name} FROM {table} ORDER BY 1 LIMIT 20"
                    ).fetchall()
                    vals = [str(r[0]) for r in vals_rows]
                    lines.append(f"      [distinct values ({card}): {', '.join(vals)}]")

        # Data-type summary for the table
        type_counts: dict = {}
        for _, row in cols.iterrows():
            t = str(row["type"]).upper().split("(")[0].strip()
            type_counts[t] = type_counts.get(t, 0) + 1
        type_summary = ", ".join(f"{t}×{c}" for t, c in sorted(type_counts.items()))
        lines.append(f"  -- column types: {type_summary}")

    # Unified view
    lines.append("\nVIEW order_products_all")
    lines.append("-" * 40)
    lines.append("  UNION ALL of order_products_prior + order_products_train")
    lines.append("  Adds column: eval_set VARCHAR ('prior' | 'train')")
    lines.append("  Use this view for ALL analytics — never query the two tables directly.")
    try:
        n_all = _safe_fetch(con, "SELECT COUNT(*) FROM order_products_all", None)
        if n_all:
            lines.append(f"  -- {n_all:,} total rows (prior + train combined)")
    except Exception:
        pass

    # Key relationships
    lines.append("\nKEY RELATIONSHIPS")
    lines.append("-" * 40)
    lines.append("  orders.user_id                → one user, many orders")
    lines.append("  orders.order_id               → order_products_all.order_id")
    lines.append("  order_products_all.product_id → products.product_id")
    lines.append("  products.aisle_id             → aisles.aisle_id")
    lines.append("  products.department_id        → departments.department_id")

    # Column notes
    lines.append("\nCOLUMN NOTES")
    lines.append("-" * 40)
    lines.append("  orders.order_dow              : 0=Sunday … 6=Saturday")
    lines.append("  orders.order_hour_of_day      : 0–23 (integer hour)")
    lines.append("  orders.days_since_prior_order : NULL for the user's very first order")
    lines.append("  order_products_all.reordered  : 1 = repeat purchase, 0 = first time")
    lines.append("  order_products_all.add_to_cart_order: position added (1 = first item)")
    lines.append("  order_products_all.eval_set   : 'prior' or 'train' (ML split, ignore for analytics)")

    # Dataset-level summary
    lines.append("\nDATASET SUMMARY")
    lines.append("-" * 40)
    lines.append(f"  Tables      : {len(tables)}")
    lines.append(f"  Total cols  : {total_cols}")
    try:
        n_users = _safe_fetch(con, "SELECT COUNT(DISTINCT user_id) FROM orders", None)
        if n_users:
            lines.append(f"  Unique users: {n_users:,}")
        n_products = _safe_fetch(con, "SELECT COUNT(*) FROM products", None)
        if n_products:
            lines.append(f"  Products    : {n_products:,}")
        n_depts = _safe_fetch(con, "SELECT COUNT(*) FROM departments", None)
        n_aisles = _safe_fetch(con, "SELECT COUNT(*) FROM aisles", None)
        if n_depts and n_aisles:
            lines.append(f"  Depts/Aisles: {n_depts} / {n_aisles}")
    except Exception:
        pass

    return "\n".join(lines)
