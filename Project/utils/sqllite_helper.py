import sqlite3
import json
import os

# SQLite database file
DB_FILE = os.path.join(os.path.dirname(__file__), "feedback.db")

# Create global connection
conn = sqlite3.connect(DB_FILE, check_same_thread=False)
conn.row_factory = sqlite3.Row  # Access rows as dicts

def init_db():
    """Initialize SQLite database and table with new columns."""
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS generation_feedback (
                session_id TEXT PRIMARY KEY,
                user_story TEXT,
                language TEXT,
                planning_output TEXT,
                codegen_output TEXT,
                swagger_output TEXT,
                tests_output TEXT,
                planning_feedback TEXT,
                codegen_feedback TEXT,
                swagger_feedback TEXT,
                tests_feedback TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        # For existing tables, add missing columns (ignore if already exists)
        columns_to_add = [
            ("language", "TEXT"),
            ("planning_output", "TEXT"),
            ("codegen_output", "TEXT"),
            ("swagger_output", "TEXT"),
            ("tests_output", "TEXT"),
            ("planning_feedback", "TEXT"),
            ("codegen_feedback", "TEXT"),
            ("swagger_feedback", "TEXT"),
            ("tests_feedback", "TEXT")
        ]
        for col_name, col_type in columns_to_add:
            try:
                conn.execute(f"ALTER TABLE generation_feedback ADD COLUMN {col_name} {col_type}")
            except sqlite3.OperationalError:
                # Column already exists
                pass
    print("[SQLite] Table ready with updated schema.")


# Initialize the DB at import
init_db()

def save_feedback(session_id, user_story, language, agent_result, feedback):
    """Insert or update a feedback entry with separate agent outputs and feedback."""
    with conn:
        conn.execute("""
            INSERT INTO generation_feedback
            (session_id, user_story, language, planning_output, codegen_output, swagger_output, tests_output,
             planning_feedback, codegen_feedback, swagger_feedback, tests_feedback)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                user_story=excluded.user_story,
                language=excluded.language,
                planning_output=excluded.planning_output,
                codegen_output=excluded.codegen_output,
                swagger_output=excluded.swagger_output,
                tests_output=excluded.tests_output,
                planning_feedback=excluded.planning_feedback,
                codegen_feedback=excluded.codegen_feedback,
                swagger_feedback=excluded.swagger_feedback,
                tests_feedback=excluded.tests_feedback;
        """, (
            session_id,
            user_story,
            language,
            json.dumps(agent_result.get("planning", {})),
            json.dumps(agent_result.get("codegen", {})),
            json.dumps(agent_result.get("swagger", {})),
            json.dumps(agent_result.get("tests", {})),
            json.dumps(feedback.get("planning", "")),
            json.dumps(feedback.get("codegen", "")),
            json.dumps(feedback.get("swagger", "")),
            json.dumps(feedback.get("tests", ""))
        ))
    print(f"[SQLite] Saved feedback for session: {session_id}")

def safe_json_load(value):
    """Safely load JSON, returning None if the value is None or empty."""
    if value is None or value == "":
        return None
    return json.loads(value)

def get_last_feedback(limit=5):
    """Retrieve the last N feedback entries by creation time."""
    with conn:
        cur = conn.execute("""
            SELECT session_id, user_story, language,
                   planning_output, codegen_output, swagger_output, tests_output,
                   planning_feedback, codegen_feedback, swagger_feedback, tests_feedback
            FROM generation_feedback
            ORDER BY created_at DESC
            LIMIT ?;
        """, (limit,))
        rows = cur.fetchall()
        results = []
        for row in rows:
            results.append({
                "session_id": row["session_id"],
                "user_story": row["user_story"],
                "language": row["language"],
                "planning_output": safe_json_load(row["planning_output"]),
                "codegen_output": safe_json_load(row["codegen_output"]),
                "swagger_output": safe_json_load(row["swagger_output"]),
                "tests_output": safe_json_load(row["tests_output"]),
                "planning_feedback": safe_json_load(row["planning_feedback"]),
                "codegen_feedback": safe_json_load(row["codegen_feedback"]),
                "swagger_feedback": safe_json_load(row["swagger_feedback"]),
                "tests_feedback": safe_json_load(row["tests_feedback"]),
            })
        return results
