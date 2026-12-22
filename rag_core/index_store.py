"""Small exact vector store with transactional document ownership."""
import sqlite3
import json
from copy import copy
from .scope import Scope
import re
from contextlib import closing
from uuid import uuid4

import numpy as np


class IndexFailure(Exception):
    pass


class Index:
    def __init__(self, path, model, profile="token-v1:200:30"):
        self.scope = Scope()
        self.profile = profile
        self.path = path
        self.model = model
        with closing(self.connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY, filename TEXT NOT NULL,
                    pages INTEGER NOT NULL, chunks INTEGER NOT NULL, model TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS passages (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL REFERENCES documents ON DELETE CASCADE,
                    page INTEGER NOT NULL, body TEXT NOT NULL, embedding BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunk_meta (
                    chunk_id INTEGER PRIMARY KEY REFERENCES passages ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL, token_count INTEGER NOT NULL,
                    section_heading TEXT, profile TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS scan_text (
                    chunk_id INTEGER PRIMARY KEY REFERENCES passages ON DELETE CASCADE,
                    metadata TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS by_document ON passages(document_id);
            """)
            # One transactional change token per library, shared across processes.
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS library_epoch (id INTEGER PRIMARY KEY, version TEXT)")
                db.execute("INSERT OR IGNORE INTO library_epoch VALUES(1,hex(randomblob(16)))")
                for table in ("documents", "passages", "chunk_meta", "scan_text"):
                    for action in ("insert", "update", "delete"):
                        db.execute(f"""CREATE TRIGGER IF NOT EXISTS epoch_{table}_{action}
                            AFTER {action} ON {table} BEGIN
                            UPDATE library_epoch SET version=hex(randomblob(16)) WHERE id=1; END""")
            # Make the one-time backfill atomic with installation of the triggers.
            # Existing libraries keep their document IDs, chunk IDs and vectors.
            with db:
                db.execute("BEGIN IMMEDIATE")
                exists = db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='passage_fts'"
                ).fetchone()
                db.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS passage_fts USING fts5(
                    body, content='passages', content_rowid='chunk_id', tokenize='porter unicode61'
                )""")
                db.execute("""CREATE TRIGGER IF NOT EXISTS passage_insert AFTER INSERT ON passages
                    BEGIN INSERT INTO passage_fts(rowid,body) VALUES(new.chunk_id,new.body); END""")
                db.execute("""CREATE TRIGGER IF NOT EXISTS passage_delete AFTER DELETE ON passages
                    BEGIN INSERT INTO passage_fts(passage_fts,rowid,body)
                          VALUES('delete',old.chunk_id,old.body); END""")
                db.execute("""CREATE TRIGGER IF NOT EXISTS passage_update AFTER UPDATE OF body ON passages
                    BEGIN INSERT INTO passage_fts(passage_fts,rowid,body)
                          VALUES('delete',old.chunk_id,old.body);
                          INSERT INTO passage_fts(rowid,body) VALUES(new.chunk_id,new.body); END""")
                if not exists:
                    db.execute("INSERT INTO passage_fts(passage_fts) VALUES('rebuild')")

    def version(self):
        with closing(self.connect()) as db:
            return db.execute("SELECT version FROM library_epoch WHERE id=1").fetchone()[0]

    def scoped(self, scope):
        if scope == self.scope:
            return self
        view = copy(self)
        view.scope = scope
        return view

    @property
    def body(self):
        return "scoped(p.body,m.section_heading)" if self.scope.section_heading else "p.body"

    def lexical(self, question, limit):
        """Escape FTS operators by treating each user term as a literal."""
        from .answers import STOP
        words = dict.fromkeys(w for w in re.findall(r"[^\W_]+", question.lower()) if w not in STOP)
        if not words:
            return []
        expression = " OR ".join(f'"{w}"' for w in list(words)[:48])
        where, values = self.scope.sql()
        with closing(self.connect()) as db:
            return [dict(row) for row in db.execute(f"""
                SELECT p.document_id,d.filename AS document,p.page,p.chunk_id,{self.body} AS body
                FROM passage_fts JOIN passages p ON p.chunk_id=passage_fts.rowid
                JOIN documents d ON d.document_id=p.document_id
                JOIN chunk_meta m ON m.chunk_id=p.chunk_id
                WHERE passage_fts MATCH ? AND d.model=? AND {where}
                ORDER BY bm25(passage_fts),p.chunk_id LIMIT ?
            """, (expression, self.model, *values, limit))]

    def contextual(self, rows):
        """For cross-encoding only. No changes to quotes or persistent vectors."""
        with closing(self.connect()) as db:
            result = []
            for row in rows:
                title = db.execute("SELECT section_heading FROM chunk_meta WHERE chunk_id=?",
                                   (row["chunk_id"],)).fetchone()
                heading = self.scope.section_heading or (title[0] if title else "") or ""
                prefix = f"{row['document'][:48]} {heading[:80]}"
                result.append({**row, "body": prefix + "\n" + row["body"]})
            return result

    def neighbors(self, rows):
        """One adjacent chunk each way, same document, physical page and heading."""
        where, values = self.scope.sql()
        seen = {row["chunk_id"] for row in rows}
        with closing(self.connect()) as db:
            for hit in rows[:2]:
                for row in db.execute(f"""
                    SELECT p.document_id,d.filename AS document,p.page,p.chunk_id,{self.body} AS body
                    FROM passages p JOIN documents d USING(document_id) JOIN chunk_meta m USING(chunk_id)
                    JOIN chunk_meta anchor ON anchor.chunk_id=?
                    WHERE p.document_id=? AND p.page=? AND {where}
                      AND m.section_heading IS anchor.section_heading
                      AND abs(m.chunk_index-anchor.chunk_index)=1 ORDER BY p.chunk_id
                """, (hit["chunk_id"], hit["document_id"], hit["page"], *values)):
                    if row["chunk_id"] not in seen:
                        seen.add(row["chunk_id"])
                        yield dict(row)

    def connect(self):
        db = sqlite3.connect(self.path)
        db.create_function("scoped", 2, self.scope.clip, deterministic=True)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def check_compatible(self, transaction=None):
        from .config import RagError
        if transaction is None:
            with closing(self.connect()) as db:
                return self.check_compatible(db)
        if transaction.execute("""
            SELECT 1 FROM passages p JOIN documents d USING(document_id)
            LEFT JOIN chunk_meta m USING(chunk_id)
            WHERE m.profile IS NULL OR m.profile != ? OR d.model != ? LIMIT 1
        """, (self.profile, self.model)).fetchone():
            raise RagError(409, "reindex_required",
                           "Index settings differ. Keep this database and upload original PDFs to a new one.")

    def add(self, filename, pages, passages, vectors, details=None, scans=None):
        doc = dict(document_id=uuid4().hex, filename=filename, pages=pages,
                   chunks=len(passages), status="indexed")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self.check_compatible(db)
            db.execute("INSERT INTO documents VALUES (:document_id,:filename,:pages,:chunks,:model)",
                       {**doc, "model": self.model})
            if details is None:
                from .chunking import load_tokenizer
                tok, _ = load_tokenizer(self.model)
                details = [(len(tok.encode(t, add_special_tokens=False).ids), None) for _, t in passages]
            for i, ((page, text), vector, (tokens, title)) in enumerate(
                    zip(passages, vectors, details, strict=True)):
                row = db.execute(
                    "INSERT INTO passages(document_id,page,body,embedding) VALUES (?,?,?,?)",
                    (doc["document_id"], page, text, vector.astype("<f4").tobytes()))
                db.execute("INSERT INTO chunk_meta VALUES (?,?,?,?,?)",
                           (row.lastrowid, i, tokens, title, self.profile))
                if scans and i in scans:
                    db.execute("INSERT INTO scan_text VALUES (?,?)",
                               (row.lastrowid, json.dumps(scans[i])))
        return doc

    def documents(self):
        with closing(self.connect()) as db:
            return [dict(row) for row in db.execute(
                "SELECT document_id,filename,pages,chunks,'indexed' AS status FROM documents ORDER BY rowid")]

    def chunks(self, doc_id):
        with closing(self.connect()) as db:
            items = [dict(row) for row in db.execute(
                """SELECT p.chunk_id,p.page,p.body AS text,p.document_id,d.filename,
                          p.page AS page_number, m.chunk_index,m.token_count,m.section_heading,s.metadata
                   FROM passages p JOIN documents d USING(document_id)
                   LEFT JOIN chunk_meta m USING(chunk_id)
                   LEFT JOIN scan_text s USING(chunk_id)
                   WHERE p.document_id=? ORDER BY p.chunk_id""", (doc_id,))]
            for row in items:
                metadata = row.pop("metadata")
                if metadata:
                    row["ocr"] = json.loads(metadata)
            return items

    def delete(self, doc_id):
        with closing(self.connect()) as db, db:
            return db.execute("DELETE FROM documents WHERE document_id=?", (doc_id,)).rowcount

    def uses_ocr(self, sources):
        """Mark OCR citations without changing the public source fields."""
        with closing(self.connect()) as db:
            return any(db.execute("SELECT 1 FROM scan_text WHERE chunk_id=?",
                                  (s["chunk_id"],)).fetchone() for s in sources)

    def still_indexed(self, sources):
        # The model may have taken seconds while another request deleted a source.
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            where, values = self.scope.sql()
            return all(db.execute(f"""
                SELECT 1 FROM passages p JOIN documents d USING(document_id) JOIN chunk_meta m USING(chunk_id)
                WHERE p.chunk_id=? AND p.document_id=? AND p.page=? AND d.filename=? AND {where}
            """, (s["chunk_id"], s["document_id"], s["page"], s["document"], *values)).fetchone()
                       for s in sources)

    def text_pages(self):
        """Group indexed text by document and page in original chunk order."""
        from itertools import groupby
        with closing(self.connect()) as db:
            where, values = self.scope.sql()
            rows = db.execute(f"""
                SELECT p.document_id,d.filename AS document,p.page,p.chunk_id,{self.body} AS body
                FROM passages p JOIN documents d USING(document_id) JOIN chunk_meta m USING(chunk_id)
                WHERE d.model=? AND {where} ORDER BY p.document_id,p.page,p.chunk_id
            """, (self.model, *values)).fetchall()
        for _, page in groupby(rows, key=lambda r: (r["document_id"], r["page"])):
            yield [dict(row) for row in page]

    def search(self, query, top_k, threshold):
        with closing(self.connect()) as db:
            where, values = self.scope.sql()
            rows = db.execute(f"""
                SELECT p.document_id,d.filename AS document,p.page,p.chunk_id,{self.body} AS body,d.model,p.embedding
                FROM passages p JOIN documents d USING(document_id) JOIN chunk_meta m USING(chunk_id)
                WHERE {where} ORDER BY p.chunk_id
            """, values).fetchall()
        hits = []
        for row in rows:
            hit = dict(row)
            if hit.pop("model") != self.model:
                raise IndexFailure("Incompatible embedding model")
            try:
                vector = np.frombuffer(hit.pop("embedding"), dtype="<f4")
                if not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-3):
                    raise IndexFailure("Invalid vector norm")
                score = float(vector @ query)
                if not np.isfinite(score):
                    raise IndexFailure("Invalid vector")
            except (TypeError, ValueError) as exc:
                raise IndexFailure("Unreadable vector") from exc
            if score >= threshold:
                hits.append((score, hit))
        hits.sort(key=lambda pair: pair[0], reverse=True)
        return [hit for _, hit in hits[:top_k]]
