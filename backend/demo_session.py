import os
import re
import secrets
import tempfile
import time
import threading
from pathlib import Path
from http.cookies import SimpleCookie

PUBLIC_DEMO = os.getenv("PUBLIC_DEMO", "0") == "1"

SESSION_DIR = Path(tempfile.mkdtemp(prefix="wellspan_"))
SESSION_TTL = 3600
MAX_SESSIONS = 100

LOCK = threading.Lock()
SESSIONS = {}


def cleanup_sessions():
    now = time.time()

    for token, expiry in list(SESSIONS.items()):
        if expiry <= now:
            database = SESSION_DIR / (token + ".db")

            try:
                database.unlink(missing_ok=True)
            except OSError:
                continue

            SESSIONS.pop(token, None)


def get_session(cookie_header):
    cookie = SimpleCookie()

    try:
        cookie.load(cookie_header or "")
    except Exception:
        cookie = SimpleCookie()

    item = cookie.get("wellspan_session")
    token = item.value if item else ""

    with LOCK:
        cleanup_sessions()
        now = time.time()

        if (
            re.fullmatch(r"[a-f0-9]{64}", token)
            and token in SESSIONS
        ):
            SESSIONS[token] = now + SESSION_TTL
            return token, SESSION_DIR / (token + ".db")

        if len(SESSIONS) >= MAX_SESSIONS:
            raise ValueError(
                "Demo capacity reached. Try again later."
            )

        token = secrets.token_hex(32)
        SESSIONS[token] = now + SESSION_TTL

        return token, SESSION_DIR / (token + ".db")


def session_cookie(token):
    return (
        f"wellspan_session={token}; "
        "Path=/; HttpOnly; Secure; SameSite=Strict; "
        "Max-Age=3600"
    )