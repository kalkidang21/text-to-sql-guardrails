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
- [x] **2a:** Create `InputCheckResult` and basic empty / min / max length validation
- [x] **2b:** Add prompt-injection & jailbreak pattern blocker
- [x] **2c:** Add off-topic / non-data intent filter and runnable test cases

### Chunk 3 — Deterministic SQL Guardrails (`src/sql_guard.py`)
- [x] **3a:** Parse generated SQL safely into an AST (using `sqlglot`, not fragile regex)
- [x] **3b:** Enforce single read-only `SELECT` statements (block `DELETE`, `DROP`, `UPDATE`, stacked queries)
- [x] **3c:** Schema hallucination check — verify every referenced table and column exists in `get_schema()`
- [x] **3d:** Block private/PII columns (`salary`, `ssn`) and auto-enforce row `LIMIT`

### Chunk 4 — Grounded AI SQL Generator (`src/sql_generator.py`)
- [x] **4a:** Build structured prompt with live DB schema + business glossary (e.g., revenue = `completed` orders only)
- [x] **4b:** Implement LLM provider adapter (with structured JSON output: `sql`, `reasoning`, `assumptions`) + offline mock mode for testing
- [x] **4c:** Add bounded self-correction loop (retry once if a non-security schema error occurs)

### Chunk 5 — Hallucination Detection (`src/hallucination.py`)
- [x] **5a:** Result sanity checks (catch zero-row filter mismatches, e.g. wrong status/city spelling)
- [x] **5b:** Semantic alignment verifier (check whether SQL logic truly matches the user's English question)
- [x] **5c:** Answer faithfulness check (verify numbers in the English summary match the actual SQL result rows)
- [x] **5d:** Output PII masking (redact accidental emails/SSNs in returned cells)

### Chunk 6 — Full Pipeline & Compliance Audit Log (`src/pipeline.py`)
- [x] **6a:** Connect all checkpoints end-to-end into one clean pipeline function
- [x] **6b:** Add append-only compliance audit log (`audit_log.jsonl`) recording every request, SQL, check outcome, and verdict

### Chunk 7 — Interactive Web UI & Adversarial Test Suite
- [x] **7a:** Build interactive web UI (`app.py`) displaying live green/red badges for every guardrail checkpoint, SQL, assumptions, results, and audit trail
- [x] **7b:** Add automated adversarial test suite (`tests/`) covering SQL injection, prompt injection, PII leaks, fake columns, and silent wrong-math traps

---

## Project Structure

```text
text-to-sql-guardrails/
├── app.py                     # Zero-dependency web UI server (http://127.0.0.1:8501)
├── static/
│   └── index.html             # Compliance dashboard (9 one-click demos + live Audit Log)
├── src/
│   ├── db.py                  # Sample SQLite company DB, schema inspector & read-only (?mode=ro) runner
│   ├── input_guard.py         # Checkpoint 1: length, prompt-injection/jailbreak & off-topic filters
│   ├── sql_guard.py           # Checkpoint 2: sqlglot AST parser, SELECT-only, schema check, PII blocker & LIMIT
│   ├── sql_generator.py       # Grounded prompt + glossary, uniform LLM adapter (Mock + OpenAI-compatible) & 1-retry loop
│   ├── hallucination.py       # Checkpoint 3: sanity checks, semantic verifier, faithfulness check & PII output masking
│   └── pipeline.py            # End-to-end orchestrator + append-only compliance audit log (audit_log.jsonl)
├── tests/
│   └── test_adversarial.py    # 22 automated adversarial & compliance tests (Python unittest)
└── requirements.txt           # Only 1 dependency: sqlglot>=25.0.0
```

---

## Quick Start

### 1. Install the single dependency
```bash
pip install -r requirements.txt
```

### 2. Launch the Interactive Web UI
```bash
python app.py
```
Open **http://127.0.0.1:8501** in your browser.
- **Offline Mock Mode (default):** leave the optional LLM fields blank and click the 9 built-in demo buttons (happy path, email masking, prompt injection, off-topic, PII salary attack, fake-column self-heal, city typo suggestion, silent wrong-math revenue, and hallucinated summary).
- **Live LLM Mode:** expand **"Connect a Live LLM API"** and enter any OpenAI-compatible API key, model, and base URL (works with Gemini's OpenAI endpoint, OpenAI, Groq, or local Ollama).

### 3. Run the Automated Adversarial Test Suite
```bash
python -m unittest discover -s tests -v
python app.py --check
```

---

## Free Cloud Deployment (Render)

This repo includes [render.yaml](render.yaml) and [Procfile](Procfile) with automatic `0.0.0.0:$PORT` binding, a `/health` probe, and SSRF host allowlisting for public deployments:

1. Sign in at https://render.com with your GitHub account.
2. Click **New + → Blueprint** (or **Web Service**) and select `kalkidang21/text-to-sql-guardrails`.
3. Confirm the **Free** plan (`buildCommand: pip install -r requirements.txt`, `startCommand: python app.py`) and click **Deploy**.
4. Open your public `https://<your-service>.onrender.com` link!
