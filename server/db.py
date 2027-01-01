"""Local storage: one SQLite file for accounts, projects (which point at Hugging Face datasets), jobs, usage and messages."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone

from config import DATA

_lock = threading.RLock()
_conn = sqlite3.connect(DATA / "vector_relay.db", check_same_thread=False, isolation_level=None)
_conn.row_factory = sqlite3.Row
_conn.execute("PRAGMA journal_mode=WAL")

_conn.executescript("""
CREATE TABLE IF NOT EXISTS accounts (
  id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS api_keys (
  id TEXT PRIMARY KEY, account_id TEXT NOT NULL, name TEXT, prefix TEXT, hash TEXT UNIQUE NOT NULL,
  created REAL NOT NULL, last_used REAL);
CREATE TABLE IF NOT EXISTS projects (
  id TEXT PRIMARY KEY, account_id TEXT NOT NULL, name TEXT NOT NULL, description TEXT,
  source TEXT, schema TEXT, rows INTEGER DEFAULT 0, constitution TEXT, dql TEXT,
  hf_token TEXT, hf_repo TEXT, status TEXT DEFAULT 'ready', error TEXT,
  created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, project_id TEXT NOT NULL, account_id TEXT NOT NULL, status TEXT NOT NULL,
  mode TEXT NOT NULL, dql TEXT NOT NULL, program TEXT, stats TEXT, timeline TEXT, error TEXT,
  rows_total INTEGER DEFAULT 0, rows_done INTEGER DEFAULT 0, kept INTEGER DEFAULT 0,
  hf_url TEXT, created REAL NOT NULL, started REAL, finished REAL);
CREATE TABLE IF NOT EXISTS usage (
  day TEXT NOT NULL, account_id TEXT NOT NULL, project_id TEXT NOT NULL,
  rows_in INTEGER DEFAULT 0, kept INTEGER DEFAULT 0, dropped INTEGER DEFAULT 0,
  gemini_decisions INTEGER DEFAULT 0, model_decisions INTEGER DEFAULT 0,
  gemini_requests INTEGER DEFAULT 0, akp_checks INTEGER DEFAULT 0,
  tokens_in INTEGER DEFAULT 0, tokens_out INTEGER DEFAULT 0, cost REAL DEFAULT 0,
  PRIMARY KEY (day, account_id, project_id));
CREATE TABLE IF NOT EXISTS messages (
  id TEXT PRIMARY KEY, name TEXT, email TEXT, subject TEXT, body TEXT, created REAL NOT NULL);
""")
# columns added after the first release
for _sql in ("ALTER TABLE accounts ADD COLUMN role TEXT DEFAULT 'owner'",
             "ALTER TABLE projects ADD COLUMN hf_private INTEGER DEFAULT 1",
             "ALTER TABLE projects ADD COLUMN dataset_rows INTEGER",
             "ALTER TABLE jobs ADD COLUMN shards INTEGER DEFAULT 0",
             "ALTER TABLE jobs ADD COLUMN resumes INTEGER DEFAULT 0"):
    try:
        _conn.execute(_sql)
    except sqlite3.OperationalError:
        pass

USAGE_FIELDS = ["rows_in", "kept", "dropped", "gemini_decisions", "model_decisions", "gemini_requests",
                "akp_checks", "tokens_in", "tokens_out", "cost"]
JSON_FIELDS = {"source", "schema", "program", "stats", "timeline"}


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def q(sql: str, args=()) -> list[dict]:
    with _lock:
        rows = _conn.execute(sql, args).fetchall()
    return [decode(dict(r)) for r in rows]


def one(sql: str, args=()) -> dict | None:
    r = q(sql, args)
    return r[0] if r else None


def run(sql: str, args=()):
    with _lock:
        _conn.execute(sql, args)


def decode(row: dict) -> dict:
    for k in JSON_FIELDS & row.keys():
        if isinstance(row[k], str):
            try:
                row[k] = json.loads(row[k])
            except ValueError:
                pass
    return row


def insert(table: str, **vals):
    vals = {k: json.dumps(v) if k in JSON_FIELDS and not isinstance(v, str) and v is not None else v
            for k, v in vals.items()}
    cols = ", ".join(vals)
    run(f"INSERT INTO {table} ({cols}) VALUES ({', '.join('?' * len(vals))})", tuple(vals.values()))


def update(table: str, id_: str, **vals):
    vals = {k: json.dumps(v) if k in JSON_FIELDS and not isinstance(v, str) and v is not None else v
            for k, v in vals.items()}
    sets = ", ".join(f"{k} = ?" for k in vals)
    run(f"UPDATE {table} SET {sets} WHERE id = ?", (*vals.values(), id_))


def today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def add_usage(account_id: str, project_id: str, **delta):
    delta = {k: v for k, v in delta.items() if k in USAGE_FIELDS and v}
    if not delta:
        return
    day = today()
    with _lock:
        _conn.execute("INSERT OR IGNORE INTO usage (day, account_id, project_id) VALUES (?, ?, ?)",
                      (day, account_id, project_id))
        sets = ", ".join(f"{k} = {k} + ?" for k in delta)
        _conn.execute(f"UPDATE usage SET {sets} WHERE day = ? AND account_id = ? AND project_id = ?",
                      (*delta.values(), day, account_id, project_id))


def now() -> float:
    return time.time()


def rows_today(account_id: str) -> int:
    """Rows an account's runs and live streams processed today."""
    r = one("SELECT SUM(rows_in) AS n FROM usage WHERE day = ? AND account_id = ?", (today(), account_id))
    return int((r or {}).get("n") or 0)


def spent_today(account_id: str | None = None, role: str | None = None) -> float:
    """Gemini spend today, for one account or for every account with a role."""
    if account_id:
        r = one("SELECT SUM(cost) AS c FROM usage WHERE day = ? AND account_id = ?", (today(), account_id))
    else:
        r = one("SELECT SUM(u.cost) AS c FROM usage u JOIN accounts a ON a.id = u.account_id WHERE u.day = ? AND a.role = ?",
                (today(), role))
    return (r or {}).get("c") or 0.0
