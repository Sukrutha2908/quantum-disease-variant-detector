
# Authentication and User Management
import os
import sqlite3
import hashlib
import secrets
import hmac

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "users.db")

ITERATIONS = 310_000


def _hash_password(password: str) -> str:
    """Create a salted PBKDF2 password hash."""
    salt = secrets.token_bytes(16)
    key = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        ITERATIONS
    )
    return f"pbkdf2_sha256${ITERATIONS}${salt.hex()}${key.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    """Verify both new PBKDF2 and legacy SHA-256 hashes."""

    if stored_hash.startswith("pbkdf2_sha256$"):
        try:
            _, iterations, salt_hex, key_hex = stored_hash.split("$")
            salt = bytes.fromhex(salt_hex)
            expected = bytes.fromhex(key_hex)

            actual = hashlib.pbkdf2_hmac(
                "sha256",
                password.encode("utf-8"),
                salt,
                int(iterations)
            )
            return hmac.compare_digest(actual, expected)
        except (ValueError, TypeError):
            return False

    # Backward compatibility with existing accounts
    legacy_hash = hashlib.sha256(
        ("quantum_genomics_salt_2026" + password).encode("utf-8")
    ).hexdigest()

    return hmac.compare_digest(legacy_hash, stored_hash)


def init_user_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                full_name TEXT NOT NULL,
                institution TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        existing = conn.execute(
            "SELECT id FROM users WHERE username = ?",
            ("researcher",)
        ).fetchone()

        if not existing:
            conn.execute("""
                INSERT INTO users
                (username, email, password_hash, full_name, institution)
                VALUES (?, ?, ?, ?, ?)
            """, (
                "researcher",
                "researcher@genomics.edu",
                _hash_password("quantum123"),
                "Dr. Quantum Researcher",
                "Genomic Medicine Institute"
            ))


def register_user(
    username: str,
    email: str,
    password: str,
    full_name: str = "",
    institution: str = ""
):
    init_user_db()

    username = (username or "").strip().lower()
    email = (email or "").strip().lower()
    password = password or ""

    if not email or "@" not in email or "." not in email:
        return False, "Please enter a valid email address."

    if len(username) < 3:
        return False, "Username must be at least 3 characters."

    if len(password) < 8:
        return False, "Password must be at least 8 characters."

    if not full_name.strip():
        full_name = username.capitalize()

    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("""
                INSERT INTO users
                (username, email, password_hash, full_name, institution)
                VALUES (?, ?, ?, ?, ?)
            """, (
                username,
                email,
                _hash_password(password),
                full_name.strip(),
                (institution or "").strip()
            ))

        return True, "Account created successfully."

    except sqlite3.IntegrityError as error:
        if "username" in str(error).lower():
            return False, "Username already exists."
        if "email" in str(error).lower():
            return False, "Email already registered."
        return False, "Account already exists."


def authenticate_user(login_identifier: str, password: str):
    init_user_db()

    login_identifier = (login_identifier or "").strip().lower()

    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("""
            SELECT id, username, email, password_hash,
                   full_name, institution
            FROM users
            WHERE username = ? OR email = ?
        """, (login_identifier, login_identifier)).fetchone()

        if not row:
            return False, "No account found with this username or email."

        user_id, username, email, stored_hash, full_name, institution = row

        if not _verify_password(password or "", stored_hash):
            return False, "Incorrect password."

        # Upgrade legacy password hashes after successful login
        if not stored_hash.startswith("pbkdf2_sha256$"):
            conn.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?",
                (_hash_password(password), user_id)
            )

        return True, {
            "id": user_id,
            "username": username,
            "email": email,
            "full_name": full_name,
            "institution": institution
        }
