"""Public synchronous service for the PDF question-answering application."""
import logging
import sqlite3
from contextlib import contextmanager
from uuid import uuid4
from time import perf_counter
from .cache import AnswerCache, STATUS

from .answers import MODE, UNKNOWN, answer, excerpt_answer, section_answer, section_query
from .context_validator import highlights
from .conversation_manager import GREETING, active_turns, grounded_subject, interpret
from .memory import ConversationStore, owner_key
from .intent_classifier import INTENT
from .query_decomposer import clauses
from .query_rewriter import definitions, expand_glossary, normalize_question
from .query_router import route, section_targets
from .scope import resolve
from .config import RagError, Settings
from .embeddings import Encoder
from .reranker import Reranker
from .retriever import retrieve, fuse
from .understanding import TRACE, plan
from .index_store import Index, IndexFailure
from .ingest import MAX_BYTES, InvalidPDF, extract

__all__ = ["RagService", "RagError", "MAX_BYTES"]
log = logging.getLogger(__name__)
HELP = "Hi! Ask me about your PDFs, compare two topics or summarize a document."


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
                               self.settings.chunk_profile)
            self.memory = ConversationStore(self.index)

    def ingest(self, filename: str, data: bytes, content_type: str | None = None) -> dict:
        with operation("ingest"):
            if not isinstance(data, bytes) or not isinstance(filename, str):
                raise RagError(400, "invalid_pdf", "Supply a filename and bytes.")
            if self.settings.max_bytes and len(data) > self.settings.max_bytes:
                raise RagError(413, "too_large", f"Maximum file size is {self.settings.max_file_mb} MiB.")
            parents, details = [], []
            scans = {} if self.settings.ocr else None
            try:
                name, count, passages = extract(
                    filename, content_type, data, max_pages=self.settings.max_pages,
                    max_chars=self.settings.max_chars, size=self.settings.chunk_size,
                    overlap=self.settings.chunk_overlap, model=self.settings.model, details=details, scans=scans,
                    parents=parents, parent_size=self.settings.parent_size)
            except InvalidPDF as exc:
                raise RagError(400, "invalid_pdf", str(exc)) from None
            vectors = self.encoder.encode([text for _, text in passages])
            doc = self.index.add(name, count, passages, vectors, details, scans, parents)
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
        hits = index.expand_parents(hits)
        result = answer(self.settings, original, hits, self.reranker)
        if not result[1] and original != normalized:
            result = answer(self.settings, normalized, hits, self.reranker)
        if not result[1] and proposal.glossary_query:
            result = answer(self.settings, proposal.glossary_query, hits, self.reranker)
        if not result[1] and proposal.sub_questions:
            return self._partial(index, proposal.sub_questions, [rankings[q] for q in proposal.sub_questions])
        return result

    def _search(self, index, original, normalized, pages, key):
        """One retrieval per independent request. Interleave ranks for the joint answer."""
        parts = clauses(normalized)
        if len(parts) > 5:
            raise RagError(422, "invalid_input", "Ask up to five questions at a time.")
        if self.settings.query_mode == "always":
            return self._planned(index, original, normalized, pages, key)
        vectors = self.encoder.encode(parts)
        lists = [retrieve(index, self.settings, self.reranker, part, vec, original if len(parts) == 1 else part)
                 for part, vec in zip(parts, vectors)]
        rankings = dict(zip(parts, lists))
        hits = {}
        for rank in range(self.settings.top_k):
            for rows in lists:
                if rank < len(rows):
                    hits[rows[rank]["chunk_id"]] = rows[rank]
        context = index.expand_parents(list(hits.values()))
        result = answer(self.settings, original, context, self.reranker)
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
                context = index.expand_parents(list(hits.values()))
            result = answer(self.settings, normalized, context, self.reranker)
            if result[1]:
                return result
        if (self.settings.query_mode == "weak" and self.settings.provider in {"offline", "local"}
                and (self.settings.local_model or self.settings.provider == "local")):
            result = self._planned(index, original, normalized, pages, key, rankings)
            if result[1]:
                return result
        else:
            expanded = expand_glossary(normalized, definitions(original, pages))
            if expanded != normalized:
                vector = self.encoder.encode([expanded])[0]
                rows = retrieve(index, self.settings, self.reranker, expanded, vector, original)
                context = index.expand_parents(fuse(list(hits.values()), rows))
                result = answer(self.settings, expanded, context, self.reranker)
                if result[1]:
                    return result
        if len(parts) == 1:
            if self.settings.context and hits:
                adjacent = list(index.neighbors(list(hits.values())))
                if adjacent:
                    context = index.expand_parents(list(hits.values()) + adjacent)
                    return answer(self.settings, original, context, self.reranker)
            return result
        return self._partial(index, parts, lists)

    def _partial(self, index, parts, lists):
        """Return citations for supported clauses and identify missing parts."""
        lines, refs = [], []
        for i, (part, rows) in enumerate(zip(parts, lists), 1):
            line, sources = answer(self.settings, part, index.expand_parents(rows), self.reranker)
            lines.append(line if sources else f"Part {i}. {UNKNOWN}")
            refs.extend(s for s in sources if s not in refs)
        if not refs:
            return UNKNOWN, []
        MODE.set("partial")
        return "\n".join(lines), refs

    def _lane(self, key):
        return self.cache.lanes[int(key[-2:], 16) % len(self.cache.lanes)]

    def history(self, memory_id, filters=None):
        with operation("history"):
            owner = owner_key(memory_id)
            _, scope = resolve("history", filters, self.index)
            with self._lane(owner):
                turns = self.memory.history(owner, scope)
                return [{k: v for k, v in turn.items() if k != "subject"}
                        for turn in reversed(turns)]

    def clear_memory(self, memory_id):
        with operation("clear_memory"):
            owner = owner_key(memory_id)
            with self._lane(owner):
                self.memory.clear(owner)

    def ask(self, question: str, conversation_id: str | None = None, filters=None, *, memory_id=None) -> dict:
        MODE.set("unknown")
        STATUS.set("bypass")
        TRACE.set("bypass")
        INTENT.set("fact")
        with operation("ask"):
            if not isinstance(question, str) or not question.strip() or len(question) > 2000:
                raise RagError(422, "invalid_input", "Supply a question of 1 to 2000 characters.")
            if conversation_id is not None and (
                    not isinstance(conversation_id, str) or not conversation_id.strip()
                    or len(conversation_id) > 128 or not conversation_id.isprintable()):
                raise RagError(422, "invalid_input", "Invalid conversation ID (maximum 128 characters).")
            owner = owner_key(memory_id) if memory_id is not None else None
            session = conversation_id or uuid4().hex
            raw = question.strip()
            question = GREETING.sub("", " ".join(raw.split()))
            version = self.index.version()
            question, scope = resolve(question or "help", filters, self.index)
            index = self.index.scoped(scope)
            session_key = self.cache.key(version, owner, session, scope, self.settings)
            with self._lane(owner or session_key):
                history = self.memory.history(owner, scope) if owner else self.cache.recent(session_key)
                turns = active_turns(history, session)
                resolved, retained, recall = interpret(question, turns)
                write_key = None
                if recall is not None:
                    INTENT.set("memory")
                    MODE.set("memory")
                    text, sources = recall
                elif not resolved:
                    INTENT.set("clarify")
                    MODE.set("clarify")
                    text, sources = "Which subject do you mean?", []
                else:
                    decision = route(resolved)
                    INTENT.set(decision.intent)
                    if decision.intent in {"help", "clarify"}:
                        MODE.set(decision.intent)
                        text, sources = decision.clarification or HELP, []
                    else:
                        text, sources, write_key = self._answered(index, resolved, session_key, decision)
                if (sources and not index.still_indexed(sources)) or version != index.version():
                    return self._invalidated(session)
                subject = retained or grounded_subject(resolved, sources, INTENT.get(), MODE.get())
                turn = dict(question=raw, answer=text, sources=sources, subject=subject, mode=MODE.get())
                if owner and sources:
                    turn["ocr"] = index.uses_ocr(sources)
                if owner:
                    if not self.memory.append(owner, scope, session, version, turn):
                        return self._invalidated(session)
                else:
                    self.cache.remember(session_key, dict(turn, conversation_id=session,
                                                         sources=[dict(s) for s in sources]))
                if write_key is not None:
                    self.cache.put(write_key, text, sources, MODE.get())
                return {"answer": text, "sources": sources, "conversation_id": session}

    @staticmethod
    def _invalidated(session):
        MODE.set("unknown")
        STATUS.set("invalidated")
        return {"answer": UNKNOWN, "sources": [], "conversation_id": session}

    def _answered(self, index, question, session_key, decision):
        # The resolved question is part of the key, so identical pronouns referring
        # to different subjects cannot reuse each other's answers.
        key = self.cache.key(session_key, question)
        cached = self.cache.get(key)
        if cached:
            text, sources, mode = cached
            MODE.set(mode)
            return text, sources, None
        text, sources = self._uncached(index, question, key, decision)
        return text, sources, key

    def _overview(self, index, decision, pages, tokenizer):
        """Use scoped excerpts, keeping comparison sides independent and in order."""
        if not decision.subjects:
            if len({page[0]["document_id"] for page in pages}) > 1:
                MODE.set("clarify")
                return "Which document should I summarize? Select one or specify a topic.", []
            return excerpt_answer(highlights(row for page in pages for row in page), "summary")
        lines, refs = [], []
        missing = False
        for subject in decision.subjects:
            topic = normalize_question(subject, pages, tokenizer)
            target = section_query(topic)
            result = section_answer(target, pages) if target else None
            if not result:
                vector = self.encoder.encode([topic])[0]
                rows = retrieve(index, self.settings, self.reranker, topic, vector, subject)
                limit = 2 if decision.intent == "comparison" else 4
                result = excerpt_answer(highlights(index.expand_parents(rows), topic, limit), decision.intent)
            text, sources = result
            missing |= not sources
            lines.append(f"{subject}\n{text}" if decision.intent == "comparison" else text)
            refs.extend(s for s in sources if s not in refs)
        if not refs:
            MODE.set("unknown")
            return UNKNOWN, []
        MODE.set("partial" if missing else decision.intent)
        return "\n\n".join(lines), refs

    def _uncached(self, index, question, key, decision):
        index.check_compatible()
        pages = list(index.text_pages())
        if not pages:
            return UNKNOWN, []
        original = question
        from .chunking import load_tokenizer
        tokenizer, _ = load_tokenizer(self.settings.model)
        if decision.intent in {"summary", "comparison"}:
            return self._overview(index, decision, pages, tokenizer)
        question = normalize_question(original, pages, tokenizer)
        for target in section_targets(question, decision.intent):
            section = section_answer(target, pages)
            if section:
                if self.settings.query_mode == "always":
                    self.cache.transformation(key, lambda: plan(self.settings, original, question, pages))
                MODE.set("section")
                return section
        return self._search(index, original, question, pages, key)
