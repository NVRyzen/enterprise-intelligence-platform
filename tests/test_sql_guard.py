import sqlite3

import pytest

from eip.agents.sql_guard import AnalyticsDB, UnsafeSQLError, validate_sql
from eip.seed import build_analytics_db

TABLES = {"sales", "customers", "salaries"}


def v(sql, limit=100):
    return validate_sql(sql, known_tables=TABLES, sensitive_tables={"salaries"}, row_limit=limit)


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE sales",
        "DELETE FROM sales",
        "SELECT 1; DROP TABLE sales",
        "INSERT INTO sales VALUES (1)",
        "UPDATE sales SET revenue_usd = 0",
        "PRAGMA writable_schema = 1",
        "ATTACH DATABASE 'x.db' AS x",
        "SELECT * FROM secrets",
    ],
)
def test_rejects_unsafe(sql):
    with pytest.raises(UnsafeSQLError):
        v(sql)


def test_injects_and_clamps_limit():
    assert "LIMIT 100" in v("SELECT * FROM sales").sql
    assert "LIMIT 100" in v("SELECT * FROM sales LIMIT 100000").sql
    assert "LIMIT 5" in v("SELECT * FROM sales LIMIT 5").sql


def test_cte_and_sensitive_detection():
    res = v("WITH t AS (SELECT * FROM sales) SELECT * FROM t JOIN salaries ON 1=1")
    assert res.tables == {"sales", "salaries"}
    assert res.sensitive_tables == {"salaries"}


async def test_analytics_db_is_read_only(tmp_path):
    build_analytics_db(tmp_path / "acme.db", "acme")
    db = AnalyticsDB(tmp_path, "acme")
    assert "sales" in await db.schema()
    with pytest.raises(sqlite3.OperationalError):
        db._run("DELETE FROM sales")  # bypassing the validator still cannot write


def test_tenant_path_traversal_rejected(tmp_path):
    with pytest.raises(ValueError):
        AnalyticsDB(tmp_path, "../acme")
