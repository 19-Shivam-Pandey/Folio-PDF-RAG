"""Local chat history, independent of the answer cache and embedding index."""
from contextlib import closing
import hashlib
import json
import re

from .config import RagError

MAX_TURNS = 40
MAX_BYTES = 65536
MAX_RECORDS = 4096


def owner_key(memory_id):
    if not isinstance(memory_id, str) or not re.fullmatch(r"[a-f0-9]{32}", memory_id):
        raise RagError(422, "invalid_input", "Use a random 32-character lowercase hex memory ID.")
    return hashlib.sha256(memory_id.encode("ascii")).hexdigest()


class ConversationStore:
    """Save recent turns only for clients supplying a private memory ID."""

    def __init__(self, index):
        self.index = index
        with closing(index.connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY,
                    owner TEXT NOT NULL, scope TEXT NOT NULL,
                    session TEXT NOT NULL, payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS by_owner ON conversation_turns(owner,id);
                CREATE TRIGGER IF NOT EXISTS forget_deleted_documents
                    AFTER DELETE ON documents BEGIN DELETE FROM conversation_turns; END;
            """)

    def history(self, owner, scope):
        """Return newest first. Library edits never provide evidence via history."""
        with closing(self.index.connect()) as db:
            rows = db.execute("""
                SELECT session,payload FROM conversation_turns
                WHERE owner=? AND scope=? ORDER BY id DESC LIMIT ?
            """, (owner, repr(scope), MAX_TURNS))
            return [dict(json.loads(row["payload"]), conversation_id=row["session"]) for row in rows]

    def append(self, owner, scope, session, version, turn):
        payload = json.dumps(turn, ensure_ascii=False, separators=(",", ":"))
        if len(payload.encode("utf-8")) > MAX_BYTES:
            # An unusually large list should not evict the entire history.
            turn = {**turn, "answer": "This answer was too long to save. Ask again to view it.",
                    "sources": [], "mode": "omitted", "subject": ""}
            payload = json.dumps(turn, ensure_ascii=False)
        with closing(self.index.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT version FROM library_epoch WHERE id=1").fetchone()[0] != version:
                return False
            db.execute("INSERT INTO conversation_turns(owner,scope,session,payload) VALUES(?,?,?,?)",
                       (owner, repr(scope), session, payload))
            db.execute("""DELETE FROM conversation_turns WHERE owner=? AND id <= (
                SELECT id FROM conversation_turns WHERE owner=? ORDER BY id DESC LIMIT 1 OFFSET ?
            )""", (owner, owner, MAX_TURNS))
            db.execute("""DELETE FROM conversation_turns WHERE id <= (
                SELECT id FROM conversation_turns ORDER BY id DESC LIMIT 1 OFFSET ?
            )""", (MAX_RECORDS,))
        return True

    def clear(self, owner):
        with closing(self.index.connect()) as db, db:
            db.execute("DELETE FROM conversation_turns WHERE owner=?", (owner,))
