
import os
import sqlite3
from core.auth import DB_PATH
import uuid
import hashlib


def get_db_connection():
    """Connect to the existing user database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_report_storage():
    """Create report and activity-history tables."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

    with get_db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS uploaded_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                original_filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                status TEXT DEFAULT 'uploaded',
                uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
                    ON DELETE CASCADE
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                report_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                predicted_class TEXT,
                classification TEXT,
                confidence REAL,
                result_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (report_id) REFERENCES uploaded_reports(id)
                    ON DELETE CASCADE,
                FOREIGN KEY (user_id) REFERENCES users(id)
                    ON DELETE CASCADE
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                action TEXT NOT NULL,
                details TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
                    ON DELETE CASCADE
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_reports_user
            ON uploaded_reports(user_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_predictions_user
            ON predictions(user_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_history_user
            ON user_history(user_id)
        """)


def record_user_activity(user_id, action, details=None):
    """Record an activity for a user."""
    with get_db_connection() as conn:
        conn.execute("""
            INSERT INTO user_history (user_id, action, details)
            VALUES (?, ?, ?)
        """, (user_id, action, details))



def save_uploaded_report(user_id, uploaded_file):
    """Save an uploaded report and record it in SQLite."""

    if not user_id:
        raise ValueError("A logged-in user ID is required.")

    original_filename = os.path.basename(uploaded_file.name)
    file_extension = os.path.splitext(original_filename)[1].lower()

    if file_extension not in {".pdf", ".txt", ".csv", ".json"}:
        raise ValueError("Unsupported report file type.")

    file_bytes = uploaded_file.getvalue()

    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    if len(file_bytes) > 10 * 1024 * 1024:
        raise ValueError("File size exceeds the 10 MB limit.")

    # Create a separate folder for each user.
    upload_dir = os.path.join(
        os.path.dirname(DB_PATH),
        "uploads",
        f"user_{user_id}"
    )
    os.makedirs(upload_dir, exist_ok=True)

    unique_filename = f"{uuid.uuid4().hex}{file_extension}"
    stored_path = os.path.join(upload_dir, unique_filename)

    with open(stored_path, "wb") as file:
        file.write(file_bytes)

    try:
        with get_db_connection() as conn:
            cursor = conn.execute("""
                INSERT INTO uploaded_reports
                (user_id, original_filename, stored_path,
                 file_type, file_size_bytes, status)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                user_id,
                original_filename,
                stored_path,
                file_extension.lstrip("."),
                len(file_bytes),
                "uploaded"
            ))

            report_id = cursor.lastrowid

            conn.execute("""
                INSERT INTO user_history (user_id, action, details)
                VALUES (?, ?, ?)
            """, (
                user_id,
                "Report Uploaded",
                original_filename
            ))

        return report_id

    except Exception:
        if os.path.exists(stored_path):
            os.remove(stored_path)
        raise


def get_user_reports(user_id):
    """Return reports belonging only to the specified user."""

    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT id, original_filename, file_type,
                   file_size_bytes, status, uploaded_at
            FROM uploaded_reports
            WHERE user_id = ?
            ORDER BY uploaded_at DESC
        """, (user_id,)).fetchall()

    return [dict(row) for row in rows]
