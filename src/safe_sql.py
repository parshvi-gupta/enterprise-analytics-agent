"""Guarded, read-only DuckDB queries over one in-memory pandas dataset."""
from __future__ import annotations

from time import perf_counter
from typing import Any

import duckdb
import pandas as pd
import sqlglot
from sqlglot import exp

MAX_QUERY_CHARS = 10_000
MAX_AST_NODES = 250
MAX_RESULT_ROWS = 500
HARD_MAX_RESULT_ROWS = 5_000

_BLOCKED_FUNCTIONS = {
    "read_csv", "read_csv_auto", "read_parquet", "parquet_scan",
    "read_json", "read_json_auto", "read_text", "read_blob", "glob",
    "query", "query_table", "query_table_function", "postgres_scan",
    "sqlite_scan", "mysql_scan", "iceberg_scan", "delta_scan",
    "http_get", "http_post", "nextval",
}


def _validate_query(query: str) -> None:
    """Reject anything except one bounded SELECT over the registered dataset."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Enter a SQL query.")
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"Query exceeds the {MAX_QUERY_CHARS:,}-character limit.")

    try:
        statements = [item for item in sqlglot.parse(query, read="duckdb") if item is not None]
    except Exception as exc:
        raise ValueError(f"SQL could not be parsed ({type(exc).__name__}).") from exc

    if len(statements) != 1:
        raise ValueError("Only one SQL statement is allowed.")
    expression = statements[0]
    if not isinstance(expression, (exp.Select, exp.SetOperation)):
        raise ValueError("Only SELECT queries are allowed. DDL, DML, COPY, and PRAGMA are blocked.")

    nodes = list(expression.walk())
    if len(nodes) > MAX_AST_NODES:
        raise ValueError(f"Query is too complex (maximum {MAX_AST_NODES} SQL syntax nodes).")
    if any(isinstance(node, exp.Join) for node in nodes):
        raise ValueError("JOINs are disabled in this first SQL Lab release; query the dataset as one source.")
    if any(isinstance(node, exp.With) and node.args.get("recursive") for node in nodes):
        raise ValueError("Recursive CTEs are not allowed.")

    for node in nodes:
        if isinstance(node, exp.Table) and not isinstance(node.this, exp.Identifier):
            # Table-valued functions (including file readers) are deliberately rejected.
            raise ValueError("Table-valued functions are not allowed; query only the registered dataset.")
        if isinstance(node, exp.Func):
            function_name = str(getattr(node, "name", "") or node.sql_name()).lower()
            if function_name in _BLOCKED_FUNCTIONS:
                raise ValueError(f"The SQL function '{function_name}' is not allowed.")

    cte_names = {
        str(cte.alias_or_name).lower()
        for cte in expression.find_all(exp.CTE)
        if cte.alias_or_name
    }
    dataset_references = 0
    for table in expression.find_all(exp.Table):
        table_name = table.name.lower()
        if table_name == "dataset":
            if table.db or table.catalog:
                raise ValueError("Qualified references to dataset are not allowed.")
            dataset_references += 1
        elif table_name in cte_names:
            if table.db or table.catalog:
                raise ValueError("Qualified CTE references are not allowed.")
        else:
            raise ValueError(
                f"Table '{table.name}' is not available. Query only the registered table named dataset."
            )

    if dataset_references != 1:
        raise ValueError("The query must reference dataset exactly once.")


def execute_read_only_sql(
    df: pd.DataFrame,
    query: str,
    max_rows: int = MAX_RESULT_ROWS,
) -> dict[str, Any]:
    """Run one SELECT against an in-memory DuckDB view and return at most max_rows."""
    if not isinstance(max_rows, int) or max_rows < 1 or max_rows > HARD_MAX_RESULT_ROWS:
        return {
            "ok": False,
            "error": f"max_rows must be between 1 and {HARD_MAX_RESULT_ROWS:,}.",
        }

    try:
        _validate_query(query)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    connection = None
    started = perf_counter()
    try:
        connection = duckdb.connect(database=":memory:")
        # No filesystem/network access, extension installation, or multi-thread fan-out.
        connection.execute("SET enable_external_access = false")
        connection.execute("SET threads = 1")
        connection.execute("SET memory_limit = '256MB'")
        connection.register("dataset", df)

        cursor = connection.execute(query.strip().rstrip(";"))
        fetched = cursor.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        bounded_rows = fetched[:max_rows]
        columns = [item[0] for item in (cursor.description or [])]
        result_frame = pd.DataFrame.from_records(bounded_rows, columns=columns)

        return {
            "ok": True,
            "engine": "DuckDB (in-memory, external access disabled)",
            "data": result_frame,
            "columns": columns,
            "rows_returned": len(result_frame),
            "truncated": truncated,
            "elapsed_ms": round((perf_counter() - started) * 1000, 2),
        }
    except Exception as exc:
        detail = " ".join(str(exc).split())[:240]
        return {
            "ok": False,
            "error": f"SQL execution failed ({type(exc).__name__}): {detail}",
        }
    finally:
        if connection is not None:
            connection.close()
