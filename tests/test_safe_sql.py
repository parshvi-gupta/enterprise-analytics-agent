import pandas as pd
import pytest

from src.safe_sql import execute_read_only_sql


@pytest.fixture
def sales_df():
    return pd.DataFrame(
        {
            "region": ["East", "East", "West", "North"],
            "revenue": [100, 150, 300, 50],
            "units": [10, 15, 30, 5],
        }
    )


def test_select_aggregation_returns_computed_evidence(sales_df):
    result = execute_read_only_sql(
        sales_df,
        "SELECT region, SUM(revenue) AS revenue FROM dataset GROUP BY region ORDER BY revenue DESC",
    )

    assert result["ok"] is True
    assert result["engine"].startswith("DuckDB")
    assert result["data"].iloc[0]["region"] == "West"
    assert result["data"].iloc[0]["revenue"] == 300
    assert result["truncated"] is False


def test_select_with_cte_is_allowed(sales_df):
    result = execute_read_only_sql(
        sales_df,
        """
        WITH regional AS (
            SELECT region, SUM(revenue) AS total
            FROM dataset
            GROUP BY region
        )
        SELECT region, total FROM regional ORDER BY total DESC
        """,
    )

    assert result["ok"] is True
    assert result["data"].iloc[0]["region"] == "West"


@pytest.mark.parametrize(
    "query",
    [
        "DROP TABLE dataset",
        "DELETE FROM dataset",
        "UPDATE dataset SET revenue = 0",
        "INSERT INTO dataset VALUES ('X', 1, 1)",
        "COPY dataset TO '/tmp/export.csv'",
        "PRAGMA version",
    ],
)
def test_rejects_non_select_statements(sales_df, query):
    result = execute_read_only_sql(sales_df, query)
    assert result["ok"] is False
    assert "SELECT" in result["error"]


def test_rejects_multiple_statements(sales_df):
    result = execute_read_only_sql(
        sales_df,
        "SELECT * FROM dataset; DROP TABLE dataset",
    )
    assert result["ok"] is False
    assert "one SQL statement" in result["error"]


def test_rejects_unregistered_tables(sales_df):
    result = execute_read_only_sql(sales_df, "SELECT * FROM information_schema.tables")
    assert result["ok"] is False
    assert "not available" in result["error"]


def test_rejects_external_table_functions(sales_df):
    result = execute_read_only_sql(
        sales_df,
        "SELECT * FROM read_csv_auto('/etc/passwd')",
    )
    assert result["ok"] is False
    assert "registered dataset" in result["error"]


def test_rejects_joins_in_initial_release(sales_df):
    result = execute_read_only_sql(
        sales_df,
        "SELECT a.region FROM dataset a JOIN dataset b ON a.region = b.region",
    )
    assert result["ok"] is False
    assert "JOINs are disabled" in result["error"]


def test_requires_dataset_reference(sales_df):
    result = execute_read_only_sql(sales_df, "SELECT 1 AS value")
    assert result["ok"] is False
    assert "reference dataset exactly once" in result["error"]


def test_caps_returned_rows(sales_df):
    result = execute_read_only_sql(sales_df, "SELECT * FROM dataset ORDER BY revenue", max_rows=2)
    assert result["ok"] is True
    assert result["rows_returned"] == 2
    assert result["truncated"] is True


def test_rejects_invalid_row_cap(sales_df):
    result = execute_read_only_sql(sales_df, "SELECT * FROM dataset", max_rows=0)
    assert result["ok"] is False
    assert "max_rows" in result["error"]


def test_rejects_oversized_query(sales_df):
    result = execute_read_only_sql(sales_df, "SELECT * FROM dataset -- " + ("x" * 10_001))
    assert result["ok"] is False
    assert "character limit" in result["error"]
