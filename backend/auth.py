"""
CardioRisk AI - Authentication Module
JWT-based authentication with bcrypt password hashing and SQLite/PostgreSQL storage.
"""
import hashlib
import hmac
import base64
import json
import secrets
from datetime import datetime, timedelta
import os
import bcrypt

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
except Exception:
    pass

try:
    from backend.db_compat import (
        db_execute,
        db_insert_returning_id,
        get_db_connection,
        is_postgres,
    )
except ImportError:
    from db_compat import (
        db_execute,
        db_insert_returning_id,
        get_db_connection,
        is_postgres,
    )

_JWT_SECRET = os.getenv("SECRET_KEY") or "cardiorisk-dev-ephemeral-secret"


def is_demo_accounts_enabled() -> bool:
    """Disable seeded demo credentials when ENV=production or DISABLE_DEMO_ACCOUNTS=1."""
    if os.environ.get("ALLOW_DEMO_ACCOUNTS", "0").strip().lower() in ("1", "true", "yes"):
        return True
    if os.environ.get("DISABLE_DEMO_ACCOUNTS", "0").strip().lower() in ("1", "true", "yes"):
        return False
    return os.environ.get("ENV", "").strip().lower() != "production"


def init_auth_db():
    """Initialize users & sessions tables on SQLite or PostgreSQL."""
    conn = get_db_connection()
    cursor = conn.cursor()
    id_col = "SERIAL PRIMARY KEY" if is_postgres() else "INTEGER PRIMARY KEY AUTOINCREMENT"

    cursor.execute(f'''
        CREATE TABLE IF NOT EXISTS users (
            id {id_col},
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'patient',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY,
            user_id INTEGER,
            username TEXT,
            role TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            expires_at TIMESTAMP
        )
    ''')

    conn.commit()

    cursor.execute("SELECT COUNT(*) FROM users")
    count = cursor.fetchone()[0]

    if count == 0 and is_demo_accounts_enabled():
        db_execute(
            cursor,
            'INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)',
            ('doctor', hash_password('doctor123'), 'doctor'),
        )
        db_execute(
            cursor,
            'INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)',
            ('patient', hash_password('patient123'), 'patient'),
        )
        conn.commit()
        print("Default accounts created: doctor/doctor123, patient/patient123")
    elif count == 0:
        print("[INFO] Production mode: default demo accounts disabled; register users via /register.")

    conn.close()


def register_user(username: str, password: str, role: str = "patient"):
    """Register a new user account on SQLite or PostgreSQL."""
    init_auth_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    db_execute(cursor, "SELECT 1 FROM users WHERE username = ?", (username,))
    if cursor.fetchone():
        conn.close()
        raise ValueError("Username already exists")
    pw_hash = hash_password(password)
    user_id = db_insert_returning_id(
        cursor,
        "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
        (username, pw_hash, role),
    )
    conn.commit()
    conn.close()
    return user_id

def hash_password(password):
    """Hash password using bcrypt."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

def verify_password(password, password_hash):
    """Verify password against stored bcrypt (or legacy salted SHA-256) hash."""
    try:
        if password_hash.startswith(("$2a$", "$2b$", "$2y$")):
            return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
        salt, hash_val = password_hash.split(":")
        return hashlib.sha256((salt + password).encode()).hexdigest() == hash_val
    except Exception:
        return False

def authenticate(username, password):
    """Authenticate user, upgrade legacy hashes to bcrypt, and return user info or None."""
    conn = get_db_connection()
    cursor = conn.cursor()

    db_execute(
        cursor,
        'SELECT id, username, password_hash, role FROM users WHERE username = ?',
        (username,),
    )

    row = cursor.fetchone()
    if row and verify_password(password, row[2]):
        if not row[2].startswith(("$2a$", "$2b$", "$2y$")):
            new_hash = hash_password(password)
            db_execute(cursor, "UPDATE users SET password_hash = ? WHERE id = ?", (new_hash, row[0]))
            conn.commit()
        conn.close()
        return {
            'id': row[0],
            'username': row[1],
            'role': row[3],
            'authenticated': True
        }
    conn.close()
    return None

def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s + pad)


def create_jwt_token(user_id, username: str, role: str, session_id: str, expires_hours: int = 24) -> str:
    """Issue an HS256-signed JWT carrying user identity, role, and QR capture session_id."""
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode("utf-8"))
    exp_ts = int((datetime.utcnow() + timedelta(hours=expires_hours)).timestamp())
    payload = _b64url_encode(json.dumps({
        "sub": str(user_id),
        "username": username,
        "role": role,
        "sid": session_id,
        "exp": exp_ts,
    }).encode("utf-8"))
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = _b64url_encode(hmac.new(_JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest())
    return f"{header}.{payload}.{sig}"


def verify_jwt_token(token: str):
    """Verify HS256 JWT signature and expiration."""
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        header_b, payload_b, sig_b = parts
        signing_input = f"{header_b}.{payload_b}".encode("ascii")
        expected_sig = _b64url_encode(hmac.new(_JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest())
        if not hmac.compare_digest(sig_b, expected_sig):
            return None
        claims = json.loads(_b64url_decode(payload_b).decode("utf-8"))
        if int(claims.get("exp", 0)) < int(datetime.utcnow().timestamp()):
            return None
        return {
            "user_id": int(claims["sub"]) if str(claims.get("sub", "")).isdigit() else claims.get("sub"),
            "username": claims.get("username"),
            "role": claims.get("role", "patient"),
            "session_id": claims.get("sid", "default"),
            "authenticated": True,
        }
    except Exception:
        return None


def create_session_token(user_id, username, role):
    """Create a signed JWT and persist backing session record."""
    session_id = f"{username}-{secrets.token_hex(6)}"
    token = create_jwt_token(user_id, username, role, session_id=session_id)

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY,
            user_id INTEGER,
            username TEXT,
            role TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            expires_at TIMESTAMP
        )
    ''')

    expiry = datetime.now() + timedelta(hours=24)
    db_execute(
        cursor,
        '''
        INSERT INTO sessions (token, user_id, username, role, created_at, expires_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(token) DO UPDATE SET
            user_id = excluded.user_id,
            username = excluded.username,
            role = excluded.role,
            created_at = excluded.created_at,
            expires_at = excluded.expires_at
        ''',
        (token, user_id, username, role, datetime.now(), expiry),
    )

    conn.commit()
    conn.close()
    return token


def verify_session(token):
    """Verify JWT first, then fall back to sessions table."""
    if not token:
        return None
    jwt_claims = verify_jwt_token(token)
    if jwt_claims:
        return jwt_claims

    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        db_execute(
            cursor,
            'SELECT user_id, username, role FROM sessions WHERE token = ? AND expires_at > ?',
            (token, datetime.now()),
        )
        row = cursor.fetchone()
    except Exception:
        row = None
    finally:
        conn.close()

    if row:
        return {
            'user_id': row[0],
            'username': row[1],
            'role': row[2],
            'session_id': f"{row[1]}-legacy",
            'authenticated': True
        }

    return None


def get_user_role(username):
    """Get user role."""
    conn = get_db_connection()
    cursor = conn.cursor()
    db_execute(cursor, "SELECT role FROM users WHERE username = ?", (username,))
    row = cursor.fetchone()
    conn.close()
    return row[0] if row else None

if __name__ == "__main__":
    init_auth_db()
    print("Auth module ready.")