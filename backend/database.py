from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import sqlite3
from backend.migrations import migrate
from backend.demo_session import PUBLIC_DEMO
ROOT=Path(__file__).resolve().parents[1]
SESSION_DB=ContextVar("SESSION_DB", default=None)
def stamp(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
@contextmanager
def connect(default_db):
 c=sqlite3.connect(SESSION_DB.get() or default_db)
 try:
  c.row_factory=sqlite3.Row; c.execute('PRAGMA foreign_keys=ON')
  if PUBLIC_DEMO: c.execute('PRAGMA max_page_count=1024')
  with c: yield c
 finally: c.close()
def init(default_db):
 with connect(default_db) as c:
  migrate(c)
  c.execute("INSERT OR IGNORE INTO patients(patient_code,full_name,notes,created_at) VALUES('DEMO-001','Demo Patient','Synthetic demonstration only',?)",(stamp(),))
