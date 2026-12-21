"""
Chunk 5 (Sub-steps 5a, 5b, 5c & 5d): Hallucination Detection & Output Safety.

- 5a (Result Sanity Checks): catches misleading post-execution results such as
  empty/[(None,)] filter typos ('Completed', 'Bangalore', 'paid') and row-cap truncation.
- 5b (Semantic Alignment Verifier): catches silent wrong-math SQL that runs with zero
  errors but answers the wrong question (e.g. computing 'revenue' without filtering
  status = 'completed', missing COUNT/SUM/AVG, or missing GROUP BY). Supports both
  fast offline rule checks and an optional LLM-as-a-Judge via BaseLLMProvider.
- 5c (Answer Faithfulness Check): verifies every number cited in a natural-language
  summary actually matches a real value (or row count) in the executed SQL result rows.
- 5d (Output PII Masking): scans returned cells and summary text to redact emails
  (a***@example.com) and accidental SSNs (***-**-****) before showing output to users.
"""

from dataclasses import dataclass, field
import difflib
import json
from pathlib import Path
import re
import sqlglot
from sqlglot import errors, exp

DEFAULT_RESTRICTED_COLUMNS: set[str] = {"salary", "ssn"}

# Sub-step 5b: Patterns matching common English intent words in business questions
COUNT_INTENT_RE = re.compile(
    r"\b(how\s+many|headcount|number\s+of|count\s+of|total\s+number|total\s+employees|total\s+customers|total\s+orders)\b",
    re.IGNORECASE,
)
SUM_INTENT_RE = re.compile(
    r"\b(total\s+(?:revenue|sales|amount|spend|order\s+value)|sum\s+of)\b",
    re.IGNORECASE,
)
AVG_INTENT_RE = re.compile(r"\b(average|avg)\b", re.IGNORECASE)
GROUP_INTENT_RE = re.compile(
    r"\b(by|per|for\s+each|each)\s+(?:\w+\s+)?(city|cities|department|departments|product|products|status|statuses|customer|customers)\b",
    re.IGNORECASE,
)
REVENUE_EXCEPTION_RE = re.compile(
    r"\b(gross|all\s+orders|cancelled|canceled|refunded|status)\b",
    re.IGNORECASE,
)
JUDGE_JSON_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.IGNORECASE | re.DOTALL,
)

# Sub-step 5c: Extracts numbers like 5, -50.5, 2,900, 1,00,000 (skipping words like Q3/col1)
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:,\d+)*(?:\.\d+)?")

# Sub-step 5d: Output PII patterns (SSNs and emails inside returned cells or summaries)
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
EMAIL_RE = re.compile(
    r"\b([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b"
)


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


@dataclass
class SemanticCheckResult:
    """Sub-step 5b: Box holding whether SQL logic matches the user's English question."""

    aligned: bool
    confidence: float
    issues: list[str] = field(default_factory=list)
    used_llm_judge: bool = False


def _has_completed_status_filter(statement: exp.Expression) -> bool:
    """Return True if the SQL has `status = 'completed'` inside a WHERE clause."""
    for where_node in statement.find_all(exp.Where):
        for eq_node in where_node.find_all(exp.EQ):
            left = eq_node.left
            right = eq_node.right
            if isinstance(left, exp.Column) and isinstance(right, exp.Literal) and right.is_string:
                if left.name.lower() == "status" and right.this.lower() == "completed":
                    return True
            elif isinstance(right, exp.Column) and isinstance(left, exp.Literal) and left.is_string:
                if right.name.lower() == "status" and left.this.lower() == "completed":
                    return True
    return False


def _run_deterministic_semantic_checks(
    question: str,
    statement: exp.Expression,
) -> list[str]:
    """
    Sub-step 5b (Layer 1): Fast, offline checks for 5 common silent wrong-math traps.
    """
    issues: list[str] = []
    q_lower = question.lower()

    # Check 1: Glossary rule — 'revenue' must filter orders.status = 'completed'
    uses_orders = False
    for table_node in statement.find_all(exp.Table):
        if table_node.name.lower() == "orders":
            uses_orders = True
            break

    if (
        re.search(r"\brevenue\b", q_lower)
        and not REVENUE_EXCEPTION_RE.search(q_lower)
        and uses_orders
        and not _has_completed_status_filter(statement)
    ):
        issues.append(
            "Question asks for 'revenue', which per our glossary must filter "
            "orders.status = 'completed' (missing filter would include cancelled/refunded orders)."
        )

    # Check 2: Count/headcount intent should use COUNT()
    if COUNT_INTENT_RE.search(q_lower) and statement.find(exp.Count) is None:
        issues.append(
            "Question asks for a count/headcount, but the SQL does not use COUNT()."
        )

    # Check 3: Total/sum amount intent should use SUM()
    if SUM_INTENT_RE.search(q_lower) and statement.find(exp.Sum) is None:
        issues.append(
            "Question asks for a total/sum, but the SQL does not use SUM()."
        )

    # Check 4: Average intent should use AVG()
    if AVG_INTENT_RE.search(q_lower) and statement.find(exp.Avg) is None:
        issues.append(
            "Question asks for an average, but the SQL does not use AVG()."
        )

    # Check 5: Breakdown intent ("by city", "each department") should use GROUP BY
    if GROUP_INTENT_RE.search(q_lower) and statement.find(exp.Group) is None:
        issues.append(
            "Question asks for a per-group breakdown (by/per/each), but the SQL has no GROUP BY."
        )

    return issues


def build_semantic_judge_prompt(
    question: str,
    sql: str,
    glossary: dict[str, str] | None = None,
):
    """Sub-step 5b (Layer 2): Build a prompt asking an LLM judge if SQL matches intent."""
    from src.sql_generator import (
        DEFAULT_BUSINESS_GLOSSARY,
        SQLPrompt,
        format_glossary_text,
    )

    active_glossary = glossary if glossary is not None else DEFAULT_BUSINESS_GLOSSARY
    glossary_text = format_glossary_text(active_glossary)

    system_prompt = (
        "You are a strict SQL compliance reviewer.\n"
        "Decide whether the SQL query accurately answers the user's question under the "
        "company's Business Glossary.\n\n"
        "=== BUSINESS GLOSSARY ===\n"
        f"{glossary_text}\n\n"
        "Reply ONLY with valid JSON:\n"
        "{\n"
        '  "aligned": true,\n'
        '  "confidence": 0.95,\n'
        '  "issues": []\n'
        "}"
    )
    user_prompt = (
        f"<user_question>\n{question.strip()}\n</user_question>\n\n"
        f"<generated_sql>\n{sql.strip()}\n</generated_sql>"
    )
    return SQLPrompt(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        included_schema={},
    )


def _parse_judge_response(raw_text: str) -> tuple[bool, float, list[str]]:
    """Safely parse the LLM judge JSON into (aligned, confidence, issues)."""
    cleaned = raw_text.strip()
    match = JUDGE_JSON_FENCE_RE.match(cleaned)
    if match:
        cleaned = match.group(1).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return False, 0.5, ["Semantic judge returned invalid JSON."]

    if not isinstance(data, dict) or not isinstance(data.get("aligned"), bool):
        return False, 0.5, ["Semantic judge JSON missing boolean 'aligned' field."]

    aligned = data["aligned"]
    raw_conf = data.get("confidence", 1.0 if aligned else 0.4)
    if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool):
        confidence = max(0.0, min(1.0, float(raw_conf)))
    else:
        confidence = 1.0 if aligned else 0.4

    issues: list[str] = []
    raw_issues = data.get("issues", [])
    if isinstance(raw_issues, list):
        for item in raw_issues:
            if isinstance(item, str) and item.strip():
                issues.append(item.strip())

    if not aligned and len(issues) == 0:
        issues.append("Semantic judge flagged a mismatch between the question and SQL.")

    return aligned, confidence, issues


def verify_semantic_alignment(
    question: str,
    sql: str,
    provider=None,
    glossary: dict[str, str] | None = None,
    dialect: str = "sqlite",
) -> SemanticCheckResult:
    """
    Sub-step 5b: Verify whether the generated SQL truly answers the user's question.
    Always runs fast deterministic rule checks; if `provider` is passed, also runs
    an LLM-as-a-Judge review and combines both verdicts conservatively.
    """
    try:
        statement = sqlglot.parse_one(sql, read=dialect)
    except errors.ParseError as err:
        return SemanticCheckResult(
            aligned=False,
            confidence=0.0,
            issues=[f"Could not parse SQL for semantic verification: {err}"],
            used_llm_judge=False,
        )

    issues = _run_deterministic_semantic_checks(question, statement)
    confidence = max(0.0, round(1.0 - 0.4 * len(issues), 2))
    used_llm_judge = False

    if provider is not None:
        used_llm_judge = True
        judge_prompt = build_semantic_judge_prompt(question, sql, glossary=glossary)
        try:
            raw_judge_reply = provider.complete(judge_prompt)
            _, judge_conf, judge_issues = _parse_judge_response(raw_judge_reply)
        except Exception as err:
            judge_conf = 0.5
            judge_issues = [f"Semantic judge error: {err}"]

        for issue in judge_issues:
            if issue not in issues:
                issues.append(issue)
        confidence = min(confidence, round(judge_conf, 2))

    return SemanticCheckResult(
        aligned=len(issues) == 0,
        confidence=confidence,
        issues=issues,
        used_llm_judge=used_llm_judge,
    )


@dataclass
class FaithfulnessCheckResult:
    """Sub-step 5c: Box holding whether numbers in an English answer match the SQL rows."""

    faithful: bool
    claimed_numbers: list[str] = field(default_factory=list)
    ungrounded_numbers: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)


def _extract_numbers(text: str) -> list[tuple[str, float]]:
    """
    Find every numeric token in `text` and return [(raw_token, float_value), ...].
    Example: "Revenue was $2,900 from 5 orders." -> [("2,900", 2900.0), ("5", 5.0)]
    """
    found: list[tuple[str, float]] = []
    for token in NUMBER_RE.findall(text):
        cleaned = token.replace(",", "")
        try:
            found.append((token, float(cleaned)))
        except ValueError:
            continue
    return found


def _collect_grounded_numbers(rows: list[tuple]) -> list[float]:
    """
    Collect every real number present in `rows` (plus the total row count `len(rows)`
    so saying "Found 2 customers" or "0 rows" is treated as faithful).
    """
    grounded: list[float] = [float(len(rows))]

    for row in rows:
        for cell in row:
            if isinstance(cell, (int, float)) and not isinstance(cell, bool):
                grounded.append(float(cell))
            elif isinstance(cell, str):
                for _, num_val in _extract_numbers(cell):
                    grounded.append(num_val)

    return grounded


def check_answer_faithfulness(
    answer_text: str,
    rows: list[tuple],
    tolerance: float = 0.01,
) -> FaithfulnessCheckResult:
    """
    Sub-step 5c: Verify that every number mentioned in `answer_text` appears in `rows`
    (within `tolerance` for normal rounding like 580.333 -> 580.33).
    """
    claimed = _extract_numbers(answer_text)
    if not claimed:
        return FaithfulnessCheckResult(faithful=True)

    grounded = _collect_grounded_numbers(rows)
    claimed_tokens: list[str] = []
    ungrounded_tokens: list[str] = []
    issues: list[str] = []

    for raw_token, claimed_val in claimed:
        claimed_tokens.append(raw_token)

        matched = False
        for real_val in grounded:
            if abs(claimed_val - real_val) <= tolerance:
                matched = True
                break

        if not matched:
            ungrounded_tokens.append(raw_token)
            issues.append(
                f"Number '{raw_token}' in the summary does not match any value "
                "in the SQL result rows."
            )

    return FaithfulnessCheckResult(
        faithful=len(issues) == 0,
        claimed_numbers=claimed_tokens,
        ungrounded_numbers=ungrounded_tokens,
        issues=issues,
    )


@dataclass
class PIIMaskResult:
    """Sub-step 5d: Box holding masked output rows and a summary of what was redacted."""

    masked_rows: list[tuple]
    redaction_count: int = 0
    pii_types_found: list[str] = field(default_factory=list)


def mask_text_pii(text: str) -> tuple[str, int, list[str]]:
    """
    Sub-step 5d: Mask SSNs and email addresses inside one text string.
    Returns (masked_text, redaction_count, pii_types_found).
    """
    masked = text
    total_count = 0
    found_types: list[str] = []

    masked, ssn_count = SSN_RE.subn("***-**-****", masked)
    if ssn_count > 0:
        total_count += ssn_count
        found_types.append("ssn")

    masked, email_count = EMAIL_RE.subn(r"\1***@\2", masked)
    if email_count > 0:
        total_count += email_count
        found_types.append("email")

    return masked, total_count, found_types


def mask_output_rows(rows: list[tuple]) -> PIIMaskResult:
    """
    Sub-step 5d: Scan every string cell in SQL result rows and mask emails/SSNs.
    Leaves non-string cells (int, float, None) untouched and never mutates input rows.
    """
    masked_rows: list[tuple] = []
    total_redactions = 0
    types_seen: set[str] = set()

    for row in rows:
        new_cells: list[object] = []
        for cell in row:
            if isinstance(cell, str):
                cleaned_cell, count, found_types = mask_text_pii(cell)
                new_cells.append(cleaned_cell)
                total_redactions += count
                for pii_type in found_types:
                    types_seen.add(pii_type)
            else:
                new_cells.append(cell)
        masked_rows.append(tuple(new_cells))

    return PIIMaskResult(
        masked_rows=masked_rows,
        redaction_count=total_redactions,
        pii_types_found=sorted(types_seen),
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

    # --- 5b: Semantic alignment self-checks ---
    from src.sql_generator import MockLLMProvider

    good_revenue = verify_semantic_alignment(
        "What is our total revenue by customer city?",
        (
            "SELECT c.city, SUM(o.amount) FROM customers AS c "
            "JOIN orders AS o ON c.id = o.customer_id "
            "WHERE o.status = 'completed' GROUP BY c.city;"
        ),
    )
    bad_revenue = verify_semantic_alignment(
        "What is our total revenue?",
        "SELECT SUM(amount) FROM orders;",
    )
    gross_ok = verify_semantic_alignment(
        "What is our gross order value?",
        "SELECT SUM(amount) FROM orders;",
    )
    missing_count_and_group = verify_semantic_alignment(
        "How many employees are in each department?",
        "SELECT name, department FROM employees;",
    )
    wrong_avg = verify_semantic_alignment(
        "What is the average order amount?",
        "SELECT SUM(amount) FROM orders;",
    )
    judge_catches_city_swap = verify_semantic_alignment(
        "Show customers in Delhi",
        "SELECT name FROM customers WHERE city = 'Mumbai';",
        provider=MockLLMProvider(
            canned_response=json.dumps(
                {
                    "aligned": False,
                    "confidence": 0.25,
                    "issues": ["Question asked for Delhi, but SQL filtered Mumbai."],
                }
            )
        ),
    )
    broken_judge = verify_semantic_alignment(
        "Show customers in Delhi",
        "SELECT name FROM customers WHERE city = 'Delhi';",
        provider=MockLLMProvider(canned_response="Not valid JSON!"),
    )

    checks.extend(
        [
            (
                "5b: Accurate revenue-by-city SQL passes with confidence 1.0",
                good_revenue.aligned
                and good_revenue.confidence == 1.0
                and len(good_revenue.issues) == 0,
            ),
            (
                "5b: Revenue SQL missing status = 'completed' is flagged",
                not bad_revenue.aligned
                and bad_revenue.confidence == 0.6
                and "completed" in bad_revenue.issues[0],
            ),
            (
                "5b: Gross order value without status filter passes cleanly",
                gross_ok.aligned and gross_ok.confidence == 1.0,
            ),
            (
                "5b: Missing COUNT() and GROUP BY flags both issues",
                not missing_count_and_group.aligned
                and len(missing_count_and_group.issues) == 2
                and missing_count_and_group.confidence == 0.2,
            ),
            (
                "5b: Average question using SUM() instead of AVG() is flagged",
                not wrong_avg.aligned and "AVG()" in wrong_avg.issues[0],
            ),
            (
                "5b: Optional LLM judge catches Delhi vs Mumbai swap",
                not judge_catches_city_swap.aligned
                and judge_catches_city_swap.used_llm_judge
                and judge_catches_city_swap.confidence == 0.25
                and "Delhi" in judge_catches_city_swap.issues[0],
            ),
            (
                "5b: Broken LLM judge JSON fails safely without crashing",
                not broken_judge.aligned
                and broken_judge.used_llm_judge
                and "invalid JSON" in broken_judge.issues[0],
            ),
        ]
    )

    # --- 5c: Answer faithfulness self-checks ---
    rev_rows = [("completed", 5, 2900.0)]
    faithful_summary = check_answer_faithfulness(
        "There were 5 completed orders totaling $2,900.", rev_rows
    )
    hallucinated_summary = check_answer_faithfulness(
        "There were 5 completed orders totaling $3,500.", rev_rows
    )
    rounded_summary = check_answer_faithfulness(
        "Average order amount was $580.33.", [(580.333333,)]
    )
    row_count_summary = check_answer_faithfulness(
        "Found 2 customers in Mumbai: Aarav Sharma and Sofia Gomez.",
        [("Aarav Sharma", "Mumbai"), ("Sofia Gomez", "Mumbai")],
    )
    fabricated_on_empty = check_answer_faithfulness(
        "Total revenue was $2,900.", []
    )
    honest_empty_summary = check_answer_faithfulness(
        "No matching orders found (0 rows).", []
    )

    checks.extend(
        [
            (
                "5c: Faithful summary ($2,900 and 5 orders) passes",
                faithful_summary.faithful
                and faithful_summary.claimed_numbers == ["5", "2,900"]
                and len(faithful_summary.ungrounded_numbers) == 0,
            ),
            (
                "5c: Hallucinated number ($3,500 vs real 2900.0) is caught",
                not hallucinated_summary.faithful
                and hallucinated_summary.ungrounded_numbers == ["3,500"],
            ),
            (
                "5c: Rounded decimal ($580.33 vs 580.333333) passes within tolerance",
                rounded_summary.faithful,
            ),
            (
                "5c: Row count ('Found 2 customers') passes on text-only rows",
                row_count_summary.faithful,
            ),
            (
                "5c: Fabricated number on empty result [] is caught",
                not fabricated_on_empty.faithful
                and fabricated_on_empty.ungrounded_numbers == ["2,900"],
            ),
            (
                "5c: Honest empty-result summary ('0 rows') passes",
                honest_empty_summary.faithful,
            ),
        ]
    )

    # --- 5d: Output PII masking self-checks ---
    customer_rows = [(1, "Aarav Sharma", "aarav@example.com", "Mumbai")]
    masked_customers = mask_output_rows(customer_rows)
    accidental_ssn = mask_output_rows([("Note: SSN 123-45-6789 on file",)])
    mixed_pii = mask_output_rows(
        [(101, 500.0, None, "Contact maya@example.com or 234-56-7890")]
    )
    clean_rows = mask_output_rows([("completed", 5, 2900.0)])

    checks.extend(
        [
            (
                "5d: Masks customer email to a***@example.com without mutating input",
                masked_customers.masked_rows
                == [(1, "Aarav Sharma", "a***@example.com", "Mumbai")]
                and masked_customers.redaction_count == 1
                and masked_customers.pii_types_found == ["email"]
                and customer_rows[0][2] == "aarav@example.com",
            ),
            (
                "5d: Redacts accidental SSN hidden inside free text",
                accidental_ssn.masked_rows == [("Note: SSN ***-**-**** on file",)]
                and "123-45-6789" not in accidental_ssn.masked_rows[0][0]
                and accidental_ssn.pii_types_found == ["ssn"],
            ),
            (
                "5d: Masks both email and SSN while preserving int/float/None types",
                mixed_pii.redaction_count == 2
                and mixed_pii.pii_types_found == ["email", "ssn"]
                and mixed_pii.masked_rows[0][0] == 101
                and mixed_pii.masked_rows[0][1] == 500.0
                and mixed_pii.masked_rows[0][2] is None
                and mixed_pii.masked_rows[0][3]
                == "Contact m***@example.com or ***-**-****",
            ),
            (
                "5d: Leaves clean non-PII rows completely unchanged (0 redactions)",
                clean_rows.masked_rows == [("completed", 5, 2900.0)]
                and clean_rows.redaction_count == 0
                and clean_rows.pii_types_found == [],
            ),
        ]
    )

    print("=== Sample Warnings (5a) ===")
    print(f"Wrong case:     {wrong_case.warnings[0]}")
    print(f"Wrong city:     {wrong_city.warnings[0]}")
    print(f"SUM [(None,)]:  {sum_none.warnings[0]}")

    print("\n=== Sample Semantic Flags (5b) ===")
    print(f"Silent wrong revenue: {bad_revenue.issues[0]} (confidence={bad_revenue.confidence})")
    print(f"LLM judge catch:      {judge_catches_city_swap.issues[0]} (confidence={judge_catches_city_swap.confidence})")

    print("\n=== Sample Faithfulness Flag (5c) ===")
    print(f"Hallucinated number:  {hallucinated_summary.issues[0]}")

    print("\n=== Sample Output PII Masking (5d) ===")
    print(f"Before: {customer_rows[0]}")
    print(f"After:  {masked_customers.masked_rows[0]}")

    print("\n=== Hallucination Detection Self-Checks (5a + 5b + 5c + 5d) ===")
    passed = 0
    for label, ok in checks:
        if ok:
            passed += 1
        status = "OK  " if ok else "FAIL"
        print(f"[{status}] {label}")

    print(f"\nSummary: {passed}/{len(checks)} hallucination detection tests passed.")
    assert passed == len(checks), "Some hallucination detection tests failed!"
