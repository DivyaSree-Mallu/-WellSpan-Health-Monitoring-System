"""Transactional, additive SQLite schema migrations."""
import sqlite3
from pathlib import Path

SCHEMA = Path(__file__).with_name('schema.sql')
LATEST = 3

def migrate(c):
    if c.execute('PRAGMA user_version').fetchone()[0] == LATEST:
        return
    c.execute('BEGIN IMMEDIATE')
    try:
        version = c.execute('PRAGMA user_version').fetchone()[0]
        if version > LATEST:
            raise RuntimeError('Database schema is newer than this application')
        if version < 1:
            pending = ''
            for line in SCHEMA.read_text().splitlines(True):
                pending += line
                if sqlite3.complete_statement(pending):
                    c.execute(pending); pending = ''
            c.execute('CREATE TABLE IF NOT EXISTS analysis_results(id INTEGER PRIMARY KEY,patient_id INTEGER NOT NULL,kind TEXT,result TEXT,recorded_at TEXT, FOREIGN KEY(patient_id) REFERENCES patients(id))')
            c.execute('PRAGMA user_version=1')
        if version < 2:
            for table, column in [('analysis_results','recorded_at'),('mobility_readings','recorded_at'),('patient_ecg_events','recorded_at'),('safety_alerts','created_at')]:
                c.execute(f'CREATE INDEX IF NOT EXISTS idx_{table}_patient_time ON {table}(patient_id,{column})')
            c.execute('PRAGMA user_version=2')
        if version < 3:
            if not any(r[1] == "resolved_at" for r in c.execute("PRAGMA table_info(safety_alerts)")):
                c.execute("ALTER TABLE safety_alerts ADD COLUMN resolved_at TEXT")
            c.execute("PRAGMA user_version=3")
        c.commit()
    except BaseException:
        c.rollback(); raise
