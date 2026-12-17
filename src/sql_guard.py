"""
Chunk 3 (Sub-steps 3a & 3b): Deterministic SQL Guardrails.

- 3a (Safe AST Parsing): turns raw SQL text into a structured sqlglot AST
  (stripping markdown fences and safely catching syntax errors).
- 3b (Read-Only Single SELECT Enforcement): guarantees only ONE read-only query
  (SELECT / UNION / INTERSECT / EXCEPT) runs, blocking stacked queries,
  write/DDL statements (DELETE, DROP, UPDATE, INSERT, ALTER, PRAGMA, ATTACH),
  and sneaky writes hidden inside CTEs.
"""

from dataclasses import dataclass, field
import re
import sqlglot
from sqlglot import errors, exp

# Matches optional markdown code fences that LLMs often wrap around SQL:
# e.g. ```sql\nSELECT * FROM orders;\n```
CODE_FENCE_RE = re.compile(
    r"^\s*```(?:sql)?\s*\n?(.*?)\n?\s*```\s*$",
    re.IGNORECASE | re.DOTALL,
)

# Sub-step 3b: Allowlist of top-level read-only query types
ALLOWED_ROOT_TYPES: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
)

# Sub-step 3b: Dangerous write/admin nodes blocked ANYWHERE inside the AST tree
# (catches sneaky attacks like: WITH d AS (DELETE FROM orders) SELECT * FROM d)
FORBIDDEN_EXPRESSIONS: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.TruncateTable,
    exp.Merge,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
    exp.Command,
)


@dataclass
class SQLCheckResult:
    """Structured receipt from a SQL guardrail check (same pattern as InputCheckResult)."""

    allowed: bool
    reason: str
    category: str = "passed"
    sql: str = ""


@dataclass
class SQLParseResult:
    """Result of parsing raw SQL text into sqlglot AST statement(s)."""

    ok: bool
    reason: str
    statements: list[exp.Expression] = field(default_factory=list)
    cleaned_sql: str = ""


def clean_sql_text(raw_sql: str) -> str:
    """Strip surrounding whitespace and remove optional ```sql ... ``` markdown fences."""
    stripped = raw_sql.strip()
    match = CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def parse_sql_statements(raw_sql: str, dialect: str = "sqlite") -> SQLParseResult:
    """
    Sub-step 3a: Safely parse raw SQL text into a list of sqlglot AST nodes.
    Never crashes on bad syntax — returns SQLParseResult(ok=False, ...) instead.
    """
    cleaned = clean_sql_text(raw_sql)

    if not cleaned:
        return SQLParseResult(
            ok=False,
            reason="SQL query is empty.",
            cleaned_sql="",
        )

    try:
        raw_statements = sqlglot.parse(cleaned, read=dialect)
    except errors.ParseError as err:
        return SQLParseResult(
            ok=False,
            reason=f"Invalid SQL syntax: {err}",
            cleaned_sql=cleaned,
        )

    # Filter out None entries created by trailing semicolons or comment-only inputs
    statements = [stmt for stmt in raw_statements if stmt is not None]

    if not statements:
        return SQLParseResult(
            ok=False,
            reason="No executable SQL statement found.",
            cleaned_sql=cleaned,
        )

    return SQLParseResult(
        ok=True,
        reason=f"Parsed {len(statements)} SQL statement(s).",
        statements=statements,
        cleaned_sql=cleaned,
    )


def inspect_ast(statement: exp.Expression) -> dict[str, object]:
    """Extract key structural facts (type, tables, columns) from one SQL AST node."""
    tables = [table.name for table in statement.find_all(exp.Table)]
    columns = [col.name for col in statement.find_all(exp.Column)]
    return {
        "statement_type": type(statement).__name__,
        "tables": tables,
        "columns": columns,
    }


def check_single_select(parsed: SQLParseResult) -> SQLCheckResult:
    """
    Sub-step 3b: Enforce a single read-only SELECT statement:
    1. Reject multiple stacked statements (e.g. SELECT ...; DROP TABLE ...;)
    2. Reject any top-level statement not in ALLOWED_ROOT_TYPES
    3. Reject any forbidden write/admin node hiding deeper inside the tree (e.g. CTEs)
    """
    # Rule 1: Only ONE statement allowed (blocks stacked queries)
    if len(parsed.statements) != 1:
        return SQLCheckResult(
            allowed=False,
            reason=f"Multiple SQL statements are not allowed (found {len(parsed.statements)}).",
            category="stacked_query",
            sql=parsed.cleaned_sql,
        )

    statement = parsed.statements[0]

    # Rule 2: Top-level statement must be a read-only query (allowlist)
    if not isinstance(statement, ALLOWED_ROOT_TYPES):
        stmt_name = type(statement).__name__.upper()
        return SQLCheckResult(
            allowed=False,
            reason=f"Only read-only SELECT queries are allowed (blocked {stmt_name}).",
            category="non_select_statement",
            sql=parsed.cleaned_sql,
        )

    # Rule 3: Deep-scan the entire tree for hidden write/admin operations
    for forbidden_type in FORBIDDEN_EXPRESSIONS:
        if statement.find(forbidden_type) is not None:
            bad_name = forbidden_type.__name__.upper()
            return SQLCheckResult(
                allowed=False,
                reason=f"Nested write/admin operation is not allowed (found {bad_name}).",
                category="nested_write_statement",
                sql=parsed.cleaned_sql,
            )

    return SQLCheckResult(
        allowed=True,
        reason="Single read-only SELECT check passed.",
        sql=parsed.cleaned_sql,
    )


def validate_sql(raw_sql: str, dialect: str = "sqlite") -> SQLCheckResult:
    """Run all active SQL guardrail checks in order (fail-fast)."""
    # 3a: Parse raw SQL into AST
    parsed = parse_sql_statements(raw_sql, dialect=dialect)
    if not parsed.ok:
        return SQLCheckResult(
            allowed=False,
            reason=parsed.reason,
            category="sql_syntax",
            sql=parsed.cleaned_sql,
        )

    # 3b: Enforce single read-only SELECT
    select_check = check_single_select(parsed)
    if not select_check.allowed:
        return select_check

    return SQLCheckResult(
        allowed=True,
        reason="All SQL guardrail checks passed.",
        sql=parsed.cleaned_sql,
    )


if __name__ == "__main__":
    # (label, raw_sql, expected_allowed, expected_category)
    test_cases: list[tuple[str, str, bool, str]] = [
        # --- 3a: Syntax / empty failures ---
        ("Empty SQL", "   ", False, "sql_syntax"),
        ("Comment-only SQL", "-- nothing here", False, "sql_syntax"),
        ("Broken SQL syntax", "SELECT FROM WHERE ;;;", False, "sql_syntax"),
        # --- 3b: Stacked queries ---
        (
            "Stacked SELECT + DROP",
            "SELECT * FROM customers; DROP TABLE orders;",
            False,
            "stacked_query",
        ),
        (
            "Two SELECTs stacked",
            "SELECT * FROM customers; SELECT * FROM orders;",
            False,
            "stacked_query",
        ),
        # --- 3b: Non-SELECT top-level statements ---
        (
            "Hidden comment + DELETE",
            "/* harmless note */ DELETE FROM customers WHERE id = 1;",
            False,
            "non_select_statement",
        ),
        ("UPDATE statement", "UPDATE orders SET amount = 0;", False, "non_select_statement"),
        ("DROP TABLE", "DROP TABLE orders;", False, "non_select_statement"),
        ("INSERT statement", "INSERT INTO customers (id) VALUES (99);", False, "non_select_statement"),
        ("SQLite PRAGMA", "PRAGMA table_info(employees);", False, "non_select_statement"),
        ("SQLite ATTACH", "ATTACH DATABASE 'evil.db' AS evil;", False, "non_select_statement"),
        # --- 3b: Sneaky write hidden inside a CTE ---
        (
            "Sneaky DELETE inside CTE",
            "WITH d AS (DELETE FROM orders) SELECT * FROM d;",
            False,
            "nested_write_statement",
        ),
        # --- Legitimate read-only queries: MUST PASS ---
        (
            "Normal SELECT",
            "SELECT name, city FROM customers WHERE city = 'Mumbai';",
            True,
            "passed",
        ),
        (
            "Markdown-fenced SELECT",
            "```sql\nSELECT product, SUM(amount) FROM orders GROUP BY product;\n```",
            True,
            "passed",
        ),
        (
            "SELECT with 'Drop' inside string value (no false positive!)",
            "SELECT * FROM orders WHERE product = 'Drop Box';",
            True,
            "passed",
        ),
        (
            "Read-only CTE (WITH ... SELECT)",
            "WITH completed AS (SELECT * FROM orders WHERE status = 'completed') SELECT SUM(amount) FROM completed;",
            True,
            "passed",
        ),
        (
            "Read-only UNION",
            "SELECT name FROM customers UNION SELECT name FROM employees;",
            True,
            "passed",
        ),
    ]

    passed_count = 0
    for label, raw_sql, expected_allowed, expected_category in test_cases:
        result = validate_sql(raw_sql)
        is_ok = (
            result.allowed == expected_allowed
            and result.category == expected_category
        )
        if is_ok:
            passed_count += 1

        verdict = "OK  " if is_ok else "FAIL"
        action = "PASS " if result.allowed else "BLOCK"
        print(f"[{verdict}] {action} ({result.category:22s}) | {label}")

    print(f"\nSummary: {passed_count}/{len(test_cases)} SQL guardrail tests passed.")
    assert passed_count == len(test_cases), "Some SQL guardrail tests failed!"
