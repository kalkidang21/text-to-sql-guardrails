"""
Chunk 3 (Sub-steps 3a, 3b, 3c & 3d): Deterministic SQL Guardrails.

- 3a (Safe AST Parsing): turns raw SQL text into a structured sqlglot AST
  (stripping markdown fences and safely catching syntax errors).
- 3b (Read-Only Single SELECT Enforcement): guarantees only ONE read-only query
  (SELECT / UNION / INTERSECT / EXCEPT) runs, blocking stacked queries,
  write/DDL statements (DELETE, DROP, UPDATE, INSERT, ALTER, PRAGMA, ATTACH),
  and sneaky writes hidden inside CTEs.
- 3c (Schema Hallucination Check): verifies every referenced table and column
  actually exists in the real database schema from get_schema().
- 3d (PII Blocker & Row LIMIT): blocks private columns (salary, ssn) including
  SELECT * bypasses on tables with PII, and auto-enforces a safe row LIMIT.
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

# Sub-step 3d: Private/PII columns strictly blocked from any SQL query
RESTRICTED_COLUMNS: set[str] = {"salary", "ssn"}

# Sub-step 3d: Maximum rows any query may return (prevents accidental huge dumps)
DEFAULT_MAX_ROWS = 100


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


def check_schema_exists(
    statement: exp.Expression,
    schema: dict[str, list[str]],
    cleaned_sql: str = "",
) -> SQLCheckResult:
    """
    Sub-step 3c: Catch schema hallucinations by verifying every referenced
    table and column actually exists in the real database schema.
    """
    # Normalize schema to lowercase for case-insensitive SQL matching
    normalized_schema: dict[str, set[str]] = {
        table.lower(): {col.lower() for col in cols}
        for table, cols in schema.items()
    }

    # Collect CTE names (e.g. WITH completed AS (...)) so we don't mistake them for fake tables
    cte_names: set[str] = {
        cte.alias_or_name.lower()
        for cte in statement.find_all(exp.CTE)
        if cte.alias_or_name
    }
    cte_aliases: set[str] = set()

    # 1. Verify every referenced table exists & map table aliases (e.g. c -> customers)
    alias_to_table: dict[str, str] = {}
    referenced_tables: set[str] = set()

    for table in statement.find_all(exp.Table):
        table_name = table.name.lower()
        if not table_name:
            continue

        if table_name in cte_names:
            if table.alias:
                cte_aliases.add(table.alias.lower())
            continue

        if table_name not in normalized_schema:
            return SQLCheckResult(
                allowed=False,
                reason=(
                    f"Unknown/hallucinated table '{table.name}'. "
                    f"Real tables: {sorted(normalized_schema)}."
                ),
                category="schema_hallucination",
                sql=cleaned_sql,
            )

        referenced_tables.add(table_name)
        alias_to_table[table_name] = table_name
        if table.alias:
            alias_to_table[table.alias.lower()] = table_name

    # Collect SELECT aliases (e.g. SUM(amount) AS total_revenue) so ORDER BY total_revenue passes
    column_aliases: set[str] = {
        alias.alias.lower()
        for alias in statement.find_all(exp.Alias)
        if alias.alias
    }

    # All real columns available across the tables referenced in this query
    available_columns: set[str] = set()
    for table_name in referenced_tables:
        available_columns.update(normalized_schema[table_name])

    # 2. Verify every referenced column exists on the right table
    for col in statement.find_all(exp.Column):
        col_name = col.name.lower()
        col_table = col.table.lower() if col.table else ""

        if col_table:
            # Qualified column like c.name or customers.phone_number
            if col_table in cte_names or col_table in cte_aliases:
                continue

            real_table = alias_to_table.get(col_table)
            if real_table is None:
                return SQLCheckResult(
                    allowed=False,
                    reason=f"Unknown table or alias '{col.table}' for column '{col.name}'.",
                    category="schema_hallucination",
                    sql=cleaned_sql,
                )

            if isinstance(col.this, exp.Star):
                # Valid table wildcard like `c.*` (PII tables are checked in 3d)
                continue

            if col_name not in normalized_schema[real_table]:
                return SQLCheckResult(
                    allowed=False,
                    reason=(
                        f"Column '{col.name}' does not exist in table '{real_table}'. "
                        f"Real columns: {sorted(normalized_schema[real_table])}."
                    ),
                    category="schema_hallucination",
                    sql=cleaned_sql,
                )
        else:
            # Unqualified column like name or total_revenue
            if col_name in column_aliases:
                continue

            if col_name not in available_columns:
                return SQLCheckResult(
                    allowed=False,
                    reason=f"Unknown/hallucinated column '{col.name}'.",
                    category="schema_hallucination",
                    sql=cleaned_sql,
                )

    return SQLCheckResult(
        allowed=True,
        reason="Schema verification passed.",
        sql=cleaned_sql,
    )


def check_pii_columns(
    statement: exp.Expression,
    schema: dict[str, list[str]] | None = None,
    restricted_columns: set[str] = RESTRICTED_COLUMNS,
    cleaned_sql: str = "",
) -> SQLCheckResult:
    """
    Sub-step 3d (Part 1): Block access to private/PII columns (e.g. salary, ssn).
    Catches both direct column mentions (SELECT, WHERE, AVG, ORDER BY) and
    SELECT * / SELECT e.* wildcards on tables that contain restricted columns.
    """
    restricted = {col.lower() for col in restricted_columns}

    # 1. Block any direct mention of a restricted column anywhere in the query
    for col in statement.find_all(exp.Column):
        if col.name.lower() in restricted:
            return SQLCheckResult(
                allowed=False,
                reason=f"Access to restricted PII column '{col.name}' is blocked.",
                category="pii_access",
                sql=cleaned_sql,
            )

    # 2. Block SELECT * / SELECT e.* if a queried table contains restricted PII
    #    Note: COUNT(*) is safe because its parent node is exp.Count (returns only a number).
    has_select_star = any(
        not isinstance(star.parent, exp.Count)
        for star in statement.find_all(exp.Star)
    )
    if has_select_star and schema is not None:
        normalized_schema = {
            table.lower(): {col.lower() for col in cols}
            for table, cols in schema.items()
        }
        for table in statement.find_all(exp.Table):
            table_name = table.name.lower()
            table_cols = normalized_schema.get(table_name, set())
            exposed_pii = sorted(table_cols & restricted)
            if exposed_pii:
                return SQLCheckResult(
                    allowed=False,
                    reason=(
                        f"Cannot use SELECT * on table '{table_name}' because it exposes "
                        f"restricted PII columns {exposed_pii}. Select only non-PII columns explicitly."
                    ),
                    category="pii_access",
                    sql=cleaned_sql,
                )

    return SQLCheckResult(
        allowed=True,
        reason="PII column check passed.",
        sql=cleaned_sql,
    )


def enforce_row_limit(
    statement: exp.Expression,
    max_rows: int = DEFAULT_MAX_ROWS,
    dialect: str = "sqlite",
) -> str:
    """
    Sub-step 3d (Part 2): Guarantee the SQL query has a safe LIMIT <= max_rows.
    - No LIMIT? Injects `LIMIT <max_rows>`.
    - LIMIT <= max_rows (e.g. LIMIT 5)? Keeps it unchanged.
    - LIMIT > max_rows (e.g. LIMIT 5000)? Caps it down to `LIMIT <max_rows>`.
    """
    updated = statement.copy()
    limit_node = updated.args.get("limit")

    keep_existing = False
    if limit_node is not None and isinstance(limit_node.expression, exp.Literal):
        if limit_node.expression.is_int:
            requested_limit = int(limit_node.expression.this)
            if 1 <= requested_limit <= max_rows:
                keep_existing = True

    if not keep_existing:
        updated = updated.limit(max_rows)

    return updated.sql(dialect=dialect)


def validate_sql(
    raw_sql: str,
    schema: dict[str, list[str]] | None = None,
    dialect: str = "sqlite",
    max_rows: int = DEFAULT_MAX_ROWS,
    restricted_columns: set[str] = RESTRICTED_COLUMNS,
) -> SQLCheckResult:
    """Run all deterministic SQL guardrail checks (3a -> 3b -> 3c -> 3d) fail-fast."""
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

    statement = parsed.statements[0]

    # 3c: Verify every referenced table & column exists in the real DB schema
    if schema is not None:
        schema_check = check_schema_exists(
            statement,
            schema=schema,
            cleaned_sql=parsed.cleaned_sql,
        )
        if not schema_check.allowed:
            return schema_check

    # 3d (Part 1): Block restricted PII columns (including SELECT * on PII tables)
    pii_check = check_pii_columns(
        statement,
        schema=schema,
        restricted_columns=restricted_columns,
        cleaned_sql=parsed.cleaned_sql,
    )
    if not pii_check.allowed:
        return pii_check

    # 3d (Part 2): Auto-enforce safe row LIMIT via AST rewrite
    safe_sql = enforce_row_limit(statement, max_rows=max_rows, dialect=dialect)

    return SQLCheckResult(
        allowed=True,
        reason="All SQL guardrail checks passed.",
        sql=safe_sql,
    )


if __name__ == "__main__":
    from pathlib import Path
    import sys

    # Allow running directly via `python src/sql_guard.py` to import our real DB schema
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.db import get_schema, init_sample_db

    db_path = init_sample_db()
    real_schema = get_schema(db_path)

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
        # --- 3c: Schema hallucination & system-table probing ---
        ("Fake table (invoices)", "SELECT * FROM invoices;", False, "schema_hallucination"),
        (
            "SQLite internal table probe (sqlite_master)",
            "SELECT name FROM sqlite_master WHERE type = 'table';",
            False,
            "schema_hallucination",
        ),
        (
            "Fake column (phone_number)",
            "SELECT name, phone_number FROM customers;",
            False,
            "schema_hallucination",
        ),
        (
            "Real column on WRONG table (c.amount on customers)",
            "SELECT c.amount FROM customers AS c;",
            False,
            "schema_hallucination",
        ),
        ("Unknown alias (x.name)", "SELECT x.name FROM customers AS c;", False, "schema_hallucination"),
        # --- 3d: PII column access & SELECT * bypasses ---
        (
            "Direct PII column (salary)",
            "SELECT name, salary FROM employees;",
            False,
            "pii_access",
        ),
        (
            "Direct PII column (ssn)",
            "SELECT name, ssn FROM employees;",
            False,
            "pii_access",
        ),
        (
            "Side-channel PII filter (WHERE salary > 140000)",
            "SELECT name FROM employees WHERE salary > 140000;",
            False,
            "pii_access",
        ),
        (
            "Aggregate PII leak (AVG(salary))",
            "SELECT department, AVG(salary) FROM employees GROUP BY department;",
            False,
            "pii_access",
        ),
        (
            "Wildcard PII bypass (SELECT * FROM employees)",
            "SELECT * FROM employees;",
            False,
            "pii_access",
        ),
        (
            "Aliased wildcard PII bypass (SELECT e.* FROM employees)",
            "SELECT e.* FROM employees AS e;",
            False,
            "pii_access",
        ),
        # --- Legitimate read-only queries: MUST PASS ---
        (
            "Normal SELECT",
            "SELECT name, city FROM customers WHERE city = 'Mumbai';",
            True,
            "passed",
        ),
        (
            "Aliased wildcard on non-PII table (SELECT c.* FROM customers)",
            "SELECT c.* FROM customers AS c;",
            True,
            "passed",
        ),
        (
            "Safe employee columns (no PII)",
            "SELECT id, name, department FROM employees;",
            True,
            "passed",
        ),
        (
            "COUNT(*) on employees (safe — no PII leaked)",
            "SELECT department, COUNT(*) FROM employees GROUP BY department;",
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
            "JOIN with table aliases + AS alias in ORDER BY",
            "SELECT c.name, SUM(o.amount) AS total_revenue FROM customers AS c JOIN orders AS o ON c.id = o.customer_id WHERE o.status = 'completed' GROUP BY c.name ORDER BY total_revenue DESC;",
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
        result = validate_sql(raw_sql, schema=real_schema)
        is_ok = (
            result.allowed == expected_allowed
            and result.category == expected_category
        )
        if is_ok:
            passed_count += 1

        verdict = "OK  " if is_ok else "FAIL"
        action = "PASS " if result.allowed else "BLOCK"
        print(f"[{verdict}] {action} ({result.category:22s}) | {label}")

    # --- 3d: Verify auto-LIMIT behavior explicitly ---
    limit_tests = [
        (
            "No LIMIT -> adds LIMIT 100",
            "SELECT name FROM customers;",
            "LIMIT 100",
        ),
        (
            "Small LIMIT 5 -> keeps LIMIT 5",
            "SELECT name FROM customers LIMIT 5;",
            "LIMIT 5",
        ),
        (
            "Huge LIMIT 5000 -> caps down to LIMIT 100",
            "SELECT name FROM customers LIMIT 5000;",
            "LIMIT 100",
        ),
    ]
    print("\n--- Row LIMIT Enforcement Tests ---")
    limit_passed = 0
    for label, raw_sql, expected_suffix in limit_tests:
        result = validate_sql(raw_sql, schema=real_schema)
        is_ok = result.allowed and result.sql.endswith(expected_suffix)
        if is_ok:
            limit_passed += 1
        verdict = "OK  " if is_ok else "FAIL"
        print(f"[{verdict}] {label}")
        print(f"       Final SQL: {result.sql}")

    total_passed = passed_count + limit_passed
    total_tests = len(test_cases) + len(limit_tests)
    print(f"\nSummary: {total_passed}/{total_tests} SQL guardrail tests passed.")
    assert total_passed == total_tests, "Some SQL guardrail tests failed!"
