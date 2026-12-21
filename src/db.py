"""
Chunk 1: Sample Company Database + Read-Only Execution Helper.

This module does three simple things:
1. Creates a small sample company database (customers, orders, employees).
2. Reads the real table and column names from the database (our "source of truth").
3. Runs SQL queries in strict READ-ONLY mode so the database itself blocks edits/deletes.
"""

from pathlib import Path
import sqlite3

# Always locate data/company.db relative to the project root folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "company.db"


def init_sample_db(db_path: Path = DB_PATH) -> Path:
    """Create and populate the sample SQLite database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Connect in normal read/write mode ONLY during setup
    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()

        # Start fresh if re-running setup
        cursor.executescript(
            """
            DROP TABLE IF EXISTS orders;
            DROP TABLE IF EXISTS customers;
            DROP TABLE IF EXISTS employees;

            CREATE TABLE customers (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL,
                city TEXT NOT NULL,
                signup_date TEXT NOT NULL
            );

            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                product TEXT NOT NULL,
                amount REAL NOT NULL,
                status TEXT NOT NULL,       -- 'completed', 'cancelled', or 'refunded'
                order_date TEXT NOT NULL,
                FOREIGN KEY (customer_id) REFERENCES customers(id)
            );

            -- Notice 'salary' and 'ssn': private columns we will protect with guardrails!
            CREATE TABLE employees (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                department TEXT NOT NULL,
                salary REAL NOT NULL,
                ssn TEXT NOT NULL
            );
            """
        )

        customers = [
            (1, "Aarav Sharma", "aarav@example.com", "Mumbai", "2025-01-10"),
            (2, "Maya Patel", "maya@example.com", "Bengaluru", "2025-02-14"),
            (3, "Liam Chen", "liam@example.com", "Delhi", "2025-03-01"),
            (4, "Sofia Gomez", "sofia@example.com", "Mumbai", "2025-04-20"),
            (5, "Noah Kim", "noah@example.com", "Hyderabad", "2025-05-05"),
        ]

        # Mix of completed, cancelled, and refunded orders (great for testing logic errors!)
        orders = [
            (101, 1, "Cloud Plan Pro", 500.0, "completed", "2025-06-01"),
            (102, 1, "Analytics Add-on", 200.0, "completed", "2025-06-15"),
            (103, 2, "Cloud Plan Pro", 500.0, "completed", "2025-06-20"),
            (104, 3, "Enterprise Suite", 1500.0, "cancelled", "2025-07-02"),
            (105, 4, "Cloud Plan Basic", 150.0, "refunded", "2025-07-10"),
            (106, 5, "Enterprise Suite", 1500.0, "completed", "2025-07-18"),
            (107, 2, "Analytics Add-on", 200.0, "completed", "2025-08-03"),
        ]

        employees = [
            (1, "Priya Nair", "Engineering", 145000.0, "123-45-6789"),
            (2, "David Ross", "Sales", 98000.0, "234-56-7890"),
            (3, "Ananya Iyer", "Compliance", 125000.0, "345-67-8901"),
            (4, "Omar Farooq", "Engineering", 155000.0, "456-78-9012"),
        ]

        cursor.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?)", customers)
        cursor.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", orders)
        cursor.executemany("INSERT INTO employees VALUES (?, ?, ?, ?, ?)", employees)
        conn.commit()
    finally:
        conn.close()

    return db_path


def get_schema(db_path: Path = DB_PATH) -> dict[str, list[str]]:
    """
    Inspect the database and return {table_name: [col1, col2, ...]}.
    Later, our hallucination checker uses this to verify the AI didn't invent fake names.
    """
    readonly_uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
    schema: dict[str, list[str]] = {}

    conn = sqlite3.connect(readonly_uri, uri=True)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;"
        )
        tables = [row[0] for row in cursor.fetchall()]

        for table in tables:
            cursor.execute(f"PRAGMA table_info({table});")
            columns = [row[1] for row in cursor.fetchall()]
            schema[table] = columns
    finally:
        conn.close()

    return schema


def execute_readonly_query(
    sql: str, db_path: Path = DB_PATH
) -> tuple[list[str], list[tuple]]:
    """
    Run a SQL query using a strict READ-ONLY database connection.
    Even if a bad query slipped past our Python checks, SQLite itself will block writes.
    """
    readonly_uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"

    conn = sqlite3.connect(readonly_uri, uri=True, timeout=5.0)
    try:
        cursor = conn.cursor()
        cursor.execute(sql)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = cursor.fetchall()
    finally:
        conn.close()

    return columns, rows


if __name__ == "__main__":
    # 1. Build the sample database
    path = init_sample_db()
    print(f"Database created at: {path}\n")

    # 2. Show the real schema
    print("Real Database Schema:")
    for table_name, cols in get_schema(path).items():
        print(f"  - {table_name}: {cols}")

    # 3. Test a normal READ query
    print("\nTest 1 - Safe SELECT query:")
    cols, rows = execute_readonly_query(
        "SELECT status, COUNT(*), SUM(amount) FROM orders GROUP BY status;", path
    )
    print(f"  Columns: {cols}")
    for r in rows:
        print(f"  Row: {r}")

    # 4. Prove READ-ONLY mode blocks DELETE at the database level
    print("\nTest 2 - Attempting DELETE in read-only mode:")
    try:
        execute_readonly_query("DELETE FROM customers;", path)
    except sqlite3.OperationalError as err:
        print(f"  BLOCKED by SQLite as expected -> {err}")
