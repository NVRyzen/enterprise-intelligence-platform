"""SQL safety layer for the SQL agent.

Defence in depth for LLM-generated SQL:

1. **AST validation (sqlglot)** – exactly one statement, and it must be a read-only
   SELECT / UNION. Any DDL, DML, PRAGMA, ATTACH, or transaction control is rejected.
2. **Table allowlist** – every referenced table must exist in the tenant's analytics
   schema; sensitive tables require ``sql:sensitive`` *and* a human approval.
3. **Row limit** – a LIMIT is injected / clamped.
4. **Read-only connection** – queries run on a ``mode=ro`` SQLite connection, against a
   database file that belongs to exactly one tenant (physical tenant isolation).
"""

from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import sqlglot
from sqlglot import exp

_FORBIDDEN = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Command,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Merge,
)


class UnsafeSQLError(ValueError):
    pass


@dataclass
class ValidatedSQL:
    sql: str
    tables: set[str]
    sensitive_tables: set[str] = field(default_factory=set)


def validate_sql(
    sql: str,
    *,
    known_tables: set[str],
    sensitive_tables: set[str],
    row_limit: int,
) -> ValidatedSQL:
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except sqlglot.errors.ParseError as exc:
        raise UnsafeSQLError(f"SQL parse error: {exc}") from exc
    if len(statements) != 1:
        raise UnsafeSQLError("Exactly one SQL statement is allowed")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise UnsafeSQLError(f"Only SELECT queries are allowed (got {tree.key.upper()})")
    for node in tree.walk():
        if isinstance(node, _FORBIDDEN):
            raise UnsafeSQLError(f"Forbidden operation: {node.key.upper()}")

    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    tables = {t.name.lower() for t in tree.find_all(exp.Table) if t.name} - cte_names
    unknown = tables - {t.lower() for t in known_tables}
    if unknown:
        raise UnsafeSQLError(f"Unknown or disallowed tables: {sorted(unknown)}")

    limit = tree.args.get("limit")
    if limit is None:
        tree = tree.limit(row_limit)
    else:
        try:
            current = int(limit.expression.this)
            if current > row_limit:
                tree = tree.limit(row_limit)
        except (AttributeError, ValueError, TypeError):
            tree = tree.limit(row_limit)

    return ValidatedSQL(
        sql=tree.sql(dialect="sqlite"),
        tables=tables,
        sensitive_tables=tables & {t.lower() for t in sensitive_tables},
    )


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]

    def to_markdown(self, max_rows: int = 50) -> str:
        if not self.columns:
            return "(no columns)"
        head = "| " + " | ".join(self.columns) + " |"
        sep = "| " + " | ".join("---" for _ in self.columns) + " |"
        body = ["| " + " | ".join(str(v) for v in r) + " |" for r in self.rows[:max_rows]]
        more = [f"... ({len(self.rows) - max_rows} more rows)"] if len(self.rows) > max_rows else []
        return "\n".join([head, sep, *body, *more])


class AnalyticsDB:
    """Per-tenant, read-only analytics database."""

    def __init__(self, base_dir: Path, tenant_id: str) -> None:
        safe = "".join(ch for ch in tenant_id if ch.isalnum() or ch in "-_")
        if not safe or safe != tenant_id:
            raise ValueError("Invalid tenant id for analytics database")
        self.path = (base_dir / f"{safe}.db").resolve()

    @property
    def exists(self) -> bool:
        return self.path.exists()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=5)
        conn.execute("PRAGMA query_only = ON")
        return conn

    def _schema(self) -> dict[str, list[str]]:
        with self._connect() as conn:
            tables = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type IN ('table','view') "
                    "AND name NOT LIKE 'sqlite_%' ORDER BY name"
                )
            ]
            return {
                t: [f"{c[1]} {c[2]}" for c in conn.execute(f'PRAGMA table_info("{t}")')]
                for t in tables
            }

    async def schema(self) -> dict[str, list[str]]:
        if not self.exists:
            return {}
        return await asyncio.to_thread(self._schema)

    def _samples(self, skip: set[str], max_distinct: int) -> dict[str, dict[str, list[str]]]:
        """Distinct values of low-cardinality TEXT columns, so generated filters use real values."""
        out: dict[str, dict[str, list[str]]] = {}
        with self._connect() as conn:
            for table, cols in self._schema().items():
                if table.lower() in skip:
                    continue
                for col_def in cols:
                    name, _, ctype = col_def.partition(" ")
                    if "CHAR" not in ctype.upper() and "TEXT" not in ctype.upper():
                        continue
                    vals = conn.execute(
                        f'SELECT DISTINCT "{name}" FROM "{table}" WHERE "{name}" IS NOT NULL '
                        f"LIMIT {max_distinct + 1}"
                    ).fetchall()
                    if 0 < len(vals) <= max_distinct:
                        out.setdefault(table, {})[name] = [str(v[0]) for v in vals]
        return out

    async def sample_values(
        self, skip: set[str] | None = None, max_distinct: int = 12
    ) -> dict[str, dict[str, list[str]]]:
        if not self.exists:
            return {}
        return await asyncio.to_thread(
            self._samples, {t.lower() for t in skip or set()}, max_distinct
        )

    def _run(self, sql: str) -> QueryResult:
        with self._connect() as conn:
            cur = conn.execute(sql)
            cols = [d[0] for d in cur.description or []]
            return QueryResult(columns=cols, rows=cur.fetchall())

    async def execute(self, validated: ValidatedSQL) -> QueryResult:
        return await asyncio.to_thread(self._run, validated.sql)
