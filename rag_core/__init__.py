"""Public synchronous service for the PDF question-answering application."""
import logging
import re
import sqlite3
from contextlib import contextmanager
from uuid import uuid4
from time import perf_counter
from .cache import AnswerCache, STATUS

from .answers import MODE, UNKNOWN, answer, clauses, normalize_question, section_answer, section_query
from .scope import resolve
from .config import RagError, Settings
from .embeddings import Encoder
from .retrieval import Reranker, retrieve, fuse
from .understanding import TRACE, plan
from .index_store import Index, IndexFailure
from .ingest import MAX_BYTES, InvalidPDF, extract

__all__ = ["RagService", "RagError", "MAX_BYTES"]
log = logging.getLogger(__name__)


@contextmanager
def operation(name):
    start = perf_counter()
    try:
        yield
    except RagError as exc:
        log.warning("%s failed: %s", name, exc.code)
        raise
    except (sqlite3.Error, IndexFailure, OSError, UnicodeError, ValueError):
        log.error("%s failed: index_error", name)
        raise RagError(503, "index_error",
                       "Index unavailable. Check database access and embedding compatibility.") from None
    else:
        log.info("%s completed ms=%.1f mode=%s cache=%s", name, (perf_counter()-start)*1000,
                 MODE.get() if name == "ask" else "-", STATUS.get() if name == "ask" else "-")


class RagService:
    def __init__(self, db_path=None):
        self.settings = Settings.read(db_path)
        self.cache = AnswerCache(self.settings)
        self.encoder = Encoder(self.settings.model)
        self.reranker = Reranker(self.settings.reranker)
        with operation("open"):
            self.index = Index(self.settings.db, self.settings.model,
                               f"token-v1:{self.settings.chunk_size}:{self.settings.chunk_overlap}")

    def ingest(self, filename: str, data: bytes, content_type: str | None = None) -> dict:
        with operation("ingest"):
            if not isinstance(data, bytes) or not isinstance(filename, str):
                raise RagError(400, "invalid_pdf", "Supply a filename and bytes.")
            if self.settings.max_bytes and len(data) > self.settings.max_bytes:
                raise RagError(413, "too_large", f"Maximum file size is {self.settings.max_file_mb} MiB.")
            details = []
            scans = {} if self.settings.ocr else None
            try:
                name, count, passages = extract(
                    filename, content_type, data, max_pages=self.settings.max_pages,
                    max_chars=self.settings.max_chars, size=self.settings.chunk_size,
                    overlap=self.settings.chunk_overlap, model=self.settings.model, details=details, scans=scans)
            except InvalidPDF as exc:
                raise RagError(400, "invalid_pdf", str(exc)) from None
            vectors = self.encoder.encode([text for _, text in passages])
            doc = self.index.add(name, count, passages, vectors, details, scans)
            self.cache.clear()
            return doc

    def list_documents(self) -> list[dict]:
        with operation("list"):
            return self.index.documents()

    def list_chunks(self, document_id: str) -> list[dict]:
        with operation("chunks"):
            items = self.index.chunks(document_id)
            if not items:
                raise RagError(404, "not_found", "Document not found.")
            return items

    def delete(self, document_id: str) -> bool:
        with operation("delete"):
            if not self.index.delete(document_id):
                raise RagError(404, "not_found", "Document not found.")
            self.cache.clear()
            return True

    def _planned(self, index, original, normalized, pages, key, previous=None):
        """Keep all rewrites upstream of verification and rerank against the original."""
        proposal = self.cache.transformation(
            key, lambda: plan(self.settings, original, normalized, pages))
        questions = list(dict.fromkeys([original, *proposal.sub_questions,
                                        normalized, proposal.corrected_query, *proposal.expanded_queries]))
        rankings = dict(previous or {})
        pending = [q for q in questions if q not in rankings]
        if previous and not pending:
            return UNKNOWN, []
        if pending:
            for q, vec in zip(pending, self.encoder.encode(pending)):
                rankings[q] = retrieve(index, self.settings, self.reranker, q, vec, original)
        candidates = fuse(*(rankings[q] for q in questions))
        if self.settings.retrieval == "hybrid" and len(questions) > 1:
            candidates = self.reranker.rank(original, candidates[:24])
        hits = candidates[:self.settings.top_k]
        # Preserve evidence for each requested clause even when the joint question
        # ranks a single topic highly. Verification never uses a model paraphrase.
        for part in proposal.sub_questions:
            hits.extend(row for row in rankings[part][:1] if row not in hits)
        if self.settings.context and hits:
            hits.extend(index.neighbors(hits))
        result = answer(self.settings, original, hits, self.reranker)
        if not result[1] and original != normalized:
            result = answer(self.settings, normalized, hits, self.reranker)
        if not result[1] and proposal.glossary_query:
            result = answer(self.settings, proposal.glossary_query, hits, self.reranker)
        if not result[1] and proposal.sub_questions:
            return self._partial(proposal.sub_questions, [rankings[q] for q in proposal.sub_questions])
        return result

    def _search(self, index, original, normalized, pages, key):
        """One retrieval per independent request. Interleave ranks for the joint answer."""
        parts = clauses(normalized)
        if len(parts) > 5:
            raise RagError(422, "invalid_input", "Ask up to five questions at a time.")
        if self.settings.query_mode == "always":
            return self._planned(index, original, normalized, pages, key)
        vectors = self.encoder.encode(parts)
        lists = [retrieve(index, self.settings, self.reranker, part, vec, part)
                 for part, vec in zip(parts, vectors)]
        rankings = dict(zip(parts, lists))
        hits = {}
        for rank in range(self.settings.top_k):
            for rows in lists:
                if rank < len(rows):
                    hits[rows[rank]["chunk_id"]] = rows[rank]
        result = answer(self.settings, original, list(hits.values()), self.reranker)
        if result[1]:
            return result
        if original != normalized:
            # At most one retry. Preserve the user's words for reranking.
            if normalized not in rankings:
                query = self.encoder.encode([normalized])[0]
                rankings[normalized] = retrieve(index, self.settings, self.reranker,
                                                normalized, query, original)
                for row in rankings[normalized]:
                    hits[row["chunk_id"]] = row
            result = answer(self.settings, normalized, list(hits.values()), self.reranker)
            if result[1]:
                return result
        if (self.settings.query_mode == "weak" and self.settings.provider in {"offline", "local"}
                and (self.settings.local_model or self.settings.provider == "local")):
            result = self._planned(index, original, normalized, pages, key, rankings)
            if result[1]:
                return result
        if len(parts) == 1:
            if self.settings.context and hits:
                adjacent = list(index.neighbors(list(hits.values())))
                if adjacent:
                    return answer(self.settings, original, list(hits.values()) + adjacent, self.reranker)
            return result
        return self._partial(parts, lists)

    def _partial(self, parts, lists):
        """Return citations for supported clauses and identify missing parts."""
        lines, refs = [], []
        for i, (part, rows) in enumerate(zip(parts, lists), 1):
            line, sources = answer(self.settings, part, rows, self.reranker)
            lines.append(line if sources else f"Part {i}. {UNKNOWN}")
            refs.extend(s for s in sources if s not in refs)
        if not refs:
            return UNKNOWN, []
        MODE.set("partial")
        return "\n".join(lines), refs

    def ask(self, question: str, conversation_id: str | None = None, filters=None) -> dict:
        MODE.set("unknown")
        STATUS.set("bypass")
        TRACE.set("bypass")
        with operation("ask"):
            if not isinstance(question, str) or not question.strip() or len(question) > 2000:
                raise RagError(422, "invalid_input", "Supply a question of 1 to 2000 characters.")
            if conversation_id is not None and (
                    not isinstance(conversation_id, str) or not conversation_id.strip()
                    or len(conversation_id) > 128 or not conversation_id.isprintable()):
                raise RagError(422, "invalid_input", "Invalid conversation ID (maximum 128 characters).")
            question = question.strip()
            # Handle informal greetings without consuming a following PDF question.
            question = re.sub(
                r"^(?:h+i+|h+e+l+o+|h+e+y+|good\s+(?:morning|afternoon|evening))"
                r"(?:\s+(?:there|folio))?(?=$|[\s!,.?:])[\s!,.?:]*", "", question, flags=re.I)
            if not question:
                MODE.set("help")
                return {"answer": "Hi! Ask me a question about your PDFs, or ask me to list a section by name.",
                        "sources": [], "conversation_id": conversation_id or uuid4().hex}
            session = conversation_id or uuid4().hex
            version = self.index.version()
            question, scope = resolve(question, filters, self.index)
            index = self.index.scoped(scope)
            session_key = self.cache.key(version, session, scope, self.settings)
            followup = re.fullmatch(r"(?i)(?:what|how) about (?:its|their) (.{1,90}?)\??", question)
            if followup:
                subject = self.cache.topic(session_key)
                if not subject:
                    MODE.set("clarify")
                    return {"answer": "Which subject do you mean?", "sources": [], "conversation_id": session}
                question = f"What are the {followup[1]} of {subject}?"
            key = self.cache.key(session_key, question)
            with self.cache.lanes[key[-1] % len(self.cache.lanes)]:
                cached = self.cache.get(key)
                if cached:
                    text, sources, mode = cached
                    MODE.set(mode)
                else:
                    text, sources = self._uncached(index, question, key)
                if (sources and not index.still_indexed(sources)) or version != index.version():
                    MODE.set("unknown")
                    STATUS.set("invalidated")
                    text, sources = UNKNOWN, []
                elif not cached:
                    self.cache.put(key, text, sources, MODE.get())
                if not followup:
                    topic = re.fullmatch(r"(?i)(?:what (?:is|are)|define|explain) (?:the )?([^?!]{2,90})[?!.]?", question)
                    subject = topic[1] if (topic and len(sources) == 1 and len(clauses(question)) == 1
                                           and not re.search(r"(?i)\b(and|or)\b", topic[1])) else ""
                    self.cache.remember(session_key, subject)
                return {"answer": text, "sources": sources, "conversation_id": session}

    def _uncached(self, index, question, key):
        index.check_compatible()
        pages = list(index.text_pages())
        original = question
        from .chunking import load_tokenizer
        tokenizer, _ = load_tokenizer(self.settings.model)
        question = normalize_question(original, pages, tokenizer)
        target = section_query(question)
        section = section_answer(target, pages) if target else None
        if section:
            if self.settings.query_mode == "always":
                self.cache.transformation(key, lambda: plan(self.settings, original, question, pages))
            MODE.set("section")
            text, sources = section
        else:
            text, sources = self._search(index, original, question, pages, key) if pages else (UNKNOWN, [])
        return text, sources
