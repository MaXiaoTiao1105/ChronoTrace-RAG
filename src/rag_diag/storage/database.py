"""Append-only operational evidence, separate from local gold labels."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3


class Store:
    def __init__(self, path, *, read_only=False):
        self.path = Path(path)
        if read_only:
            self.connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
            return
        self.connection = sqlite3.connect(path)
        self.connection.execute("""CREATE TABLE IF NOT EXISTS records (
            id TEXT PRIMARY KEY, kind TEXT NOT NULL, parent_id TEXT,
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
            payload TEXT NOT NULL)""")

    def put(self, identifier: str, kind: str, payload: dict, parent_id=None):
        with self.connection:
            self.connection.execute("INSERT INTO records(id,kind,parent_id,payload) VALUES(?,?,?,?)",
                                    (identifier, kind, parent_id, json.dumps(payload)))

    def get(self, identifier: str) -> dict:
        row = self.connection.execute("SELECT payload FROM records WHERE id=?", (identifier,)).fetchone()
        if row is None:
            raise KeyError(identifier)
        return json.loads(row[0])

    def records(self, *, kind: str | None = None) -> list[dict]:
        """Return append-only records for audit and evaluation aggregation."""
        if kind is None:
            rows = self.connection.execute(
                "SELECT id, kind, parent_id, created_at, payload FROM records ORDER BY rowid"
            ).fetchall()
        else:
            rows = self.connection.execute(
                "SELECT id, kind, parent_id, created_at, payload FROM records WHERE kind=? ORDER BY rowid",
                (kind,),
            ).fetchall()
        return [{"id": row[0], "kind": row[1], "parent_id": row[2],
                 "created_at": row[3], "payload": json.loads(row[4])} for row in rows]

    def close(self):
        self.connection.close()

    def document_runs(self, doc_id: str):
        rows = self.connection.execute(
            """SELECT id, payload FROM records
               WHERE kind = 'run' AND json_extract(payload, '$.question.doc_id') = ?
               ORDER BY rowid""", (doc_id,))
        for run_id, payload in rows:
            yield run_id, json.loads(payload)

    def lookup(self, identifier, default=None):
        try:
            return self.get(identifier)
        except KeyError:
            return default
