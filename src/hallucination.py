"""
Chunk 5 (Sub-step 5a): Hallucination Detection - Result Sanity Checks.

Even when SQL is 100% valid and runs with zero errors, the result can still be
misleading! For example:
- WHERE status = 'Completed' (capital C) or 'paid' -> returns 0 rows or [(None,)]!
- WHERE city = 'Bangalore' -> returns 0 rows because the DB stores 'Bengaluru'!
- Returning 100 rows when LIMIT is 100 -> results may be cut off (truncated)!

5a inspects the returned rows and flags helpful warnings (never leaking PII values).
"""

from dataclasses import dataclass, field
import difflib
from pathlib import Path
import sqlglot
from sqlglot import errors, exp

DEFAULT_RESTRICTED_COLUMNS: set[str] = {"salary", "ssn"}


@dataclass
class SanityCheckResult:
    """Box holding the outcome of Step 5a's post-execution sanity checks."""

    ok: bool
    warnings: list[str] = field(default_factory=list)
    row_count: int = 0
    is_empty: bool = False
    is_truncated: bool = False


def _is_empty_result(rows: list[tuple]) -> bool:
    """
    Return True if rows is [] OR if every cell is None.
    (Note: in SQLite, `SELECT SUM(amount) ... WHERE status = 'paid'` returns [(None,)],
    NOT an empty list!)
    """
    if len(rows) == 0:
        return True

    for row in rows:
        for cell in row:
            if cell is not None:
                return False
    return True


def _extract_string_filters(
    sql: str,
    schema: dict[str, list[str]],
    restricted_columns: set[str] = DEFAULT_RESTRICTED_COLUMNS,
    dialect: str = "sqlite",
) -> list[tuple[str, str, str]]:
    """
    Parse the SQL and return a list of (table_name, col_name, text_value) for simple
    `column = 'text'` filters inside WHERE. Skips restricted PII columns.
    """
    try:
        statement = sqlglot.parse_one(sql, read=dialect)
    except errors.ParseError:
        return []

    blocked: set[str] = set()
    for col in restricted_columns:
        blocked.add(col.lower())

    # Map lowercase table names / aliases -> real table name in schema
    real_tables: dict[str, str] = {}
    for table in schema:
        real_tables[table.lower()] = table

    alias_to_table: dict[str, str] = {}
    referenced_tables: list[str] = []
    for table_node in statement.find_all(exp.Table):
        key = table_node.name.lower()
        if key in real_tables:
            real_name = real_tables[key]
            alias_to_table[key] = real_name
            if table_node.alias:
                alias_to_table[table_node.alias.lower()] = real_name
            if real_name not in referenced_tables:
                referenced_tables.append(real_name)

    filters: list[tuple[str, str, str]] = []
    for where_node in statement.find_all(exp.Where):
        for eq_node in where_node.find_all(exp.EQ):
            left = eq_node.left
            right = eq_node.right

            # Handle both `status = 'paid'` and `'paid' = status`
            if isinstance(left, exp.Column) and isinstance(right, exp.Literal) and right.is_string:
                col_node = left
                value = right.this
            elif isinstance(right, exp.Column) and isinstance(left, exp.Literal) and left.is_string:
                col_node = right
                value = left.this
            else:
                continue

            col_lower = col_node.name.lower()
            if col_lower in blocked:
                continue

            # Figure out which real table owns this column
            table_name = None
            if col_node.table:
                table_name = alias_to_table.get(col_node.table.lower())
            else:
                matches: list[str] = []
                for ref_table in referenced_tables:
                    for real_col in schema[ref_table]:
                        if real_col.lower() == col_lower:
                            matches.append(ref_table)
                if len(matches) == 1:
                    table_name = matches[0]

            if table_name is not None:
                for real_col in schema[table_name]:
                    if real_col.lower() == col_lower:
                        filters.append((table_name, real_col, value))
                        break

    return filters


def _get_distinct_values(
    table_name: str,
    col_name: str,
    schema: dict[str, list[str]],
    db_path: Path | None = None,
    limit: int = 20,
) -> list[str]:
    """Read up to `limit` unique non-NULL values of a verified schema column."""
    if table_name not in schema or col_name not in schema[table_name]:
        return []

    from src.db import DB_PATH, execute_readonly_query

    target_db = db_path if db_path is not None else DB_PATH
    query = (
        f'SELECT DISTINCT "{col_name}" FROM "{table_name}" '
        f'WHERE "{col_name}" IS NOT NULL ORDER BY "{col_name}" LIMIT {int(limit)};'
    )
    _, rows = execute_readonly_query(query, target_db)

    values: list[str] = []
    for row in rows:
        values.append(str(row[0]))
    return values


def _find_suggestion(searched: str, real_values: list[str]) -> str | None:
    """Suggest the closest real value (checks exact case-insensitive match first)."""
    lowered_map: dict[str, str] = {}
    for val in real_values:
        lowered_map[val.lower()] = val

    # 1. Exact same letters, wrong capitalization (e.g. 'Completed' -> 'completed')
    if searched.lower() in lowered_map:
        return lowered_map[searched.lower()]

    # 2. Close spelling match (e.g. 'Bangalore' -> 'Bengaluru')
    close = difflib.get_close_matches(searched.lower(), list(lowered_map), n=1, cutoff=0.6)
    if close:
        return lowered_map[close[0]]
    return None


def check_result_sanity(
    sql: str,
    rows: list[tuple],
    schema: dict[str, list[str]],
    db_path: Path | None = None,
    max_rows: int = 100,
    restricted_columns: set[str] = DEFAULT_RESTRICTED_COLUMNS,
) -> SanityCheckResult:
    """
    Sub-step 5a: Inspect query results for empty filter mismatches or truncation.
    """
    warnings: list[str] = []
    is_empty = _is_empty_result(rows)
    is_truncated = len(rows) >= max_rows

    if is_empty:
        filters = _extract_string_filters(sql, schema, restricted_columns)
        found_mismatch = False

        for table_name, col_name, searched in filters:
            real_values = _get_distinct_values(table_name, col_name, schema, db_path)
            if searched not in real_values:
                found_mismatch = True
                suggestion = _find_suggestion(searched, real_values)
                if suggestion is not None:
                    warnings.append(
                        f"Filter {table_name}.{col_name} = '{searched}' matched no data. "
                        f"Did you mean '{suggestion}'? Available values: {real_values}."
                    )
                else:
                    warnings.append(
                        f"Filter {table_name}.{col_name} = '{searched}' matched no data. "
                        f"Available values: {real_values}."
                    )

        if not found_mismatch:
            warnings.append(
                "Query returned no data (no text filter mismatch found — there may "
                "genuinely be no matching records)."
            )

    if is_truncated:
        warnings.append(
            f"Query returned {len(rows)} row(s), hitting the row limit ({max_rows}). "
            "Results may be truncated."
        )

    return SanityCheckResult(
        ok=len(warnings) == 0,
        warnings=warnings,
        row_count=len(rows),
        is_empty=is_empty,
        is_truncated=is_truncated,
    )


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.db import execute_readonly_query, get_schema, init_sample_db

    db = init_sample_db()
    real_schema = get_schema(db)

    def run_and_check(sql: str, max_rows: int = 100) -> SanityCheckResult:
        _, result_rows = execute_readonly_query(sql, db)
        return check_result_sanity(sql, result_rows, real_schema, db_path=db, max_rows=max_rows)

    normal = run_and_check("SELECT name FROM customers WHERE city = 'Mumbai';")
    wrong_case = run_and_check("SELECT id FROM orders WHERE status = 'Completed';")
    wrong_city = run_and_check("SELECT name FROM customers WHERE city = 'Bangalore';")
    sum_none = run_and_check("SELECT SUM(amount) FROM orders WHERE status = 'paid';")
    genuine_empty = run_and_check("SELECT id FROM orders WHERE status = 'completed' AND amount > 99999;")
    truncated = run_and_check("SELECT name FROM customers WHERE city = 'Mumbai';", max_rows=2)
    pii_filter = check_result_sanity(
        "SELECT name FROM employees WHERE ssn = '000-00-0000';", [], real_schema, db_path=db
    )

    checks: list[tuple[str, bool]] = [
        (
            "Normal query with results passes with 0 warnings",
            normal.ok and normal.row_count == 2 and not normal.is_empty,
        ),
        (
            "Wrong case ('Completed') suggests 'completed'",
            not wrong_case.ok and wrong_case.is_empty and "'completed'" in wrong_case.warnings[0],
        ),
        (
            "Wrong spelling ('Bangalore') suggests 'Bengaluru'",
            not wrong_city.ok and "'Bengaluru'" in wrong_city.warnings[0],
        ),
        (
            "SUM returning [(None,)] is caught and flags unknown 'paid'",
            not sum_none.ok and sum_none.is_empty and "'paid'" in sum_none.warnings[0],
        ),
        (
            "Genuine empty result (valid status, huge amount) gives gentle note",
            not genuine_empty.ok
            and genuine_empty.is_empty
            and "no text filter mismatch" in genuine_empty.warnings[0],
        ),
        (
            "Hitting max_rows cap sets is_truncated=True",
            not truncated.ok and truncated.is_truncated and not truncated.is_empty,
        ),
        (
            "Restricted PII filter never reveals real SSNs in warnings",
            "123-45-6789" not in " ".join(pii_filter.warnings),
        ),
    ]

    print("=== Sample Warnings ===")
    print(f"Wrong case:     {wrong_case.warnings[0]}")
    print(f"Wrong city:     {wrong_city.warnings[0]}")
    print(f"SUM [(None,)]:  {sum_none.warnings[0]}")

    print("\n=== Result Sanity Self-Checks (5a) ===")
    passed = 0
    for label, ok in checks:
        if ok:
            passed += 1
        status = "OK  " if ok else "FAIL"
        print(f"[{status}] {label}")

    print(f"\nSummary: {passed}/{len(checks)} sanity check tests passed.")
    assert passed == len(checks), "Some sanity check tests failed!"
