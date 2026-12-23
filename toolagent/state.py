"""Durable state outside the prompt: request log, idempotency ledger, large results."""
from __future__ import annotations

import json
import sqlite3
import time
import uuid


class Store:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS log(ts REAL, user TEXT, thread TEXT, tool TEXT, args TEXT,
                                         status TEXT, detail TEXT);
          CREATE TABLE IF NOT EXISTS ledger(key TEXT PRIMARY KEY, status TEXT, result TEXT);
          CREATE TABLE IF NOT EXISTS blobs(ref TEXT PRIMARY KEY, user TEXT, data TEXT);
        """)

    def log(self, user, thread, tool, args, status, detail=""):
        self.db.execute("INSERT INTO log VALUES(?,?,?,?,?,?,?)",
                        (time.time(), user, thread, tool, json.dumps(args)[:500], status, detail[:300]))
        self.db.commit()

    def recent(self, user, limit=5) -> list[dict]:
        rows = self.db.execute("SELECT ts,tool,args,status,detail FROM log WHERE user=? "
                               "ORDER BY rowid DESC LIMIT ?", (user, limit)).fetchall()
        return [dict(zip(("ts", "tool", "args", "status", "detail"), r)) for r in rows]

    def claim(self, key: str):
        """Returns None if this call is new; otherwise (status, result) of the earlier attempt."""
        row = self.db.execute("SELECT status,result FROM ledger WHERE key=?", (key,)).fetchone()
        if row:
            return row[0], json.loads(row[1] or "null")
        self.db.execute("INSERT INTO ledger VALUES(?, 'in_flight', NULL)", (key,))
        self.db.commit()
        return None

    def settle(self, key: str, status: str, result=None):
        if status == "failed":   # definite failure: a corrected retry is allowed
            self.db.execute("DELETE FROM ledger WHERE key=?", (key,))
        else:
            self.db.execute("UPDATE ledger SET status=?, result=? WHERE key=?",
                            (status, json.dumps(result), key))
        self.db.commit()

    def put_blob(self, user: str, data) -> str:
        ref = "res_" + uuid.uuid4().hex[:8]
        self.db.execute("INSERT INTO blobs VALUES(?,?,?)", (ref, user, json.dumps(data)))
        self.db.commit()
        return ref

    def get_blob(self, user: str, ref: str):
        row = self.db.execute("SELECT data FROM blobs WHERE ref=? AND user=?", (ref, user)).fetchone()
        return json.loads(row[0]) if row else None
