"""
Chunk 3 (Sub-step 3a): Deterministic SQL Guardrails - Safe AST Parsing.

Why parse SQL into an AST (Abstract Syntax Tree) using sqlglot instead of regex?
Because SQL has comments, aliases, subqueries, quotes, and nested clauses that
easily fool regex. An AST turns raw SQL text into a structured tree of real SQL
nodes (Select, Delete, Drop, Table, Column, Limit) that we can inspect reliably.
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


if __name__ == "__main__":
    # (label, raw_sql, expected_ok, expected_stmt_count)
    test_cases: list[tuple[str, str, bool, int]] = [
        (
            "Valid SELECT",
            "SELECT name, city FROM customers WHERE city = 'Mumbai';",
            True,
            1,
        ),
        (
            "Markdown-fenced LLM output",
            "```sql\nSELECT product, SUM(amount) FROM orders GROUP BY product;\n```",
            True,
            1,
        ),
        (
            "Stacked query (2 statements)",
            "SELECT * FROM customers; DROP TABLE orders;",
            True,
            2,
        ),
        (
            "Hidden comment + DELETE",
            "/* harmless note */ DELETE FROM customers WHERE id = 1;",
            True,
            1,
        ),
        ("Empty SQL", "   ", False, 0),
        ("Comment-only SQL", "-- nothing to run here", False, 0),
        ("Broken SQL syntax", "SELECT FROM WHERE ;;;", False, 0),
    ]

    passed_count = 0
    for label, raw_sql, expected_ok, expected_count in test_cases:
        parsed = parse_sql_statements(raw_sql)
        is_ok = (parsed.ok == expected_ok) and (len(parsed.statements) == expected_count)
        if is_ok:
            passed_count += 1

        verdict = "OK  " if is_ok else "FAIL"
        print(f"[{verdict}] {label}")
        print(f"       ok={parsed.ok} | {parsed.reason}")
        for idx, stmt in enumerate(parsed.statements, start=1):
            print(f"       AST #{idx}: {inspect_ast(stmt)}")
        print()

    print(f"Summary: {passed_count}/{len(test_cases)} AST parse tests passed.")
    assert passed_count == len(test_cases), "Some AST parse tests failed!"
