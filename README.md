# Text-to-SQL with Guardrails & Hallucination Detection

An enterprise-safe **Text-to-SQL** interface that lets users ask plain-English questions about a database while protecting the database with **multi-layer guardrails** and **hallucination detection**.

> **Why build this?**  
> Any beginner can connect an LLM to a database. Production enterprise AI requires proving to a security and compliance team that the AI **cannot delete data, leak private columns, invent fake schema names, or silently return wrong numbers**.

---

## How It Works (Safety Checkpoints)

```text
User Question (Plain English)
        │
        ▼
[Checkpoint 1] Input Guardrail       ──► Blocks empty/oversized inputs, prompt injections & off-topic asks
        │
        ▼
[AI Layer]     Text-to-SQL Generator ──► Translates English into SQL using the real database schema
        │
        ▼
[Checkpoint 2] SQL Guardrails        ──► Enforces SELECT-only, blocks PII columns (salary/ssn), verifies
        │                                 real tables/columns exist, enforces row LIMIT
        ▼
[Database]     Read-Only Execution   ──► Runs on a strict read-only DB connection (?mode=ro)
        │
        ▼
[Checkpoint 3] Hallucination Check   ──► Verifies SQL logic matches the question + summary numbers match rows
        │
        ▼
[Audit Log]    Compliance Record     ──► Saves who asked what, generated SQL, checks passed/blocked & result
```

---

## Step-by-Step Build Checklist

We are building and committing this project in small, understandable sub-steps:

### Chunk 1 — Sample Company Database & Read-Only Layer (`src/db.py`)
- [x] **1a:** Initialize project scaffold, `.gitignore`, sample SQLite database (`customers`, `orders`, `employees`), schema inspector (`get_schema`), and strict read-only query runner (`execute_readonly_query`)
- [x] **1b:** Connect GitHub repository and push Chunk 1

### Chunk 2 — Input Safety Checkpoint (`src/input_guard.py`)
- [x] **2a:** Create `InputCheckResult` and basic empty / min / max length validation *(built & committed locally — to review next)*
- [ ] **2b:** Add prompt-injection & jailbreak pattern blocker
- [ ] **2c:** Add off-topic / non-data intent filter and runnable test cases

### Chunk 3 — Deterministic SQL Guardrails (`src/sql_guard.py`)
- [ ] **3a:** Parse generated SQL safely into an AST (using `sqlglot`, not fragile regex)
- [ ] **3b:** Enforce single read-only `SELECT` statements (block `DELETE`, `DROP`, `UPDATE`, stacked queries)
- [ ] **3c:** Schema hallucination check — verify every referenced table and column exists in `get_schema()`
- [ ] **3d:** Block private/PII columns (`salary`, `ssn`) and auto-enforce row `LIMIT`

### Chunk 4 — Grounded AI SQL Generator (`src/sql_generator.py`)
- [ ] **4a:** Build structured prompt with live DB schema + business glossary (e.g., revenue = `completed` orders only)
- [ ] **4b:** Implement LLM provider adapter (with structured JSON output: `sql`, `reasoning`, `assumptions`) + offline mock mode for testing
- [ ] **4c:** Add bounded self-correction loop (retry once if a non-security schema error occurs)

### Chunk 5 — Hallucination Detection (`src/hallucination.py`)
- [ ] **5a:** Result sanity checks (catch zero-row filter mismatches, e.g. wrong status/city spelling)
- [ ] **5b:** Semantic alignment verifier (check whether SQL logic truly matches the user's English question)
- [ ] **5c:** Answer faithfulness check (verify numbers in the English summary match the actual SQL result rows)
- [ ] **5d:** Output PII masking (redact accidental emails/SSNs in returned cells)

### Chunk 6 — Full Pipeline & Compliance Audit Log (`src/pipeline.py`)
- [ ] **6a:** Connect all checkpoints end-to-end into one clean pipeline function
- [ ] **6b:** Add append-only compliance audit log (`audit_log.jsonl`) recording every request, SQL, check outcome, and verdict

### Chunk 7 — Interactive Web UI & Adversarial Test Suite
- [ ] **7a:** Build interactive web UI (`app.py`) displaying live green/red badges for every guardrail checkpoint, SQL, assumptions, results, and audit trail
- [ ] **7b:** Add automated adversarial test suite (`tests/`) covering SQL injection, prompt injection, PII leaks, fake columns, and silent wrong-math traps

---

## Quick Start (Current Progress)

Create the sample company database and run the read-only safety demo:

```bash
python src/db.py
```
