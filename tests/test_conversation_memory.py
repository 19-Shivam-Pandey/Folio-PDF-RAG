"""Memory must survive a restart without becoming evidence or crossing scopes."""
from contextlib import closing
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from rag_core import RagService
from rag_core.answers import MODE, UNKNOWN
from rag_core.memory import MAX_TURNS

A, B = "a" * 32, "b" * 32


def service(path):
    rag = RagService(path)
    rag.settings = replace(rag.settings, provider="offline", query_mode="off")
    rag.reranker.name = "off"
    rag.encoder.encode = lambda lines: np.array([[1., 0.]] * len(lines))
    return rag


@pytest.fixture
def rag(tmp_path):
    rag = service(tmp_path / "memory.db")
    rag.ingest("guide.txt", b"Cycling is physical exercise. The risks of cycling include fatigue. "
               b"Swimming is water exercise. The risks of swimming include cramps.")
    return rag


def test_reopen_new_chat_and_switch_threads(rag):
    first = rag.ask("What is cycling?", memory_id=A)
    second = rag.ask("What are its risks?", memory_id=A)
    assert first["conversation_id"] != second["conversation_id"]
    assert "fatigue" in second["answer"] and second["sources"]
    rag.ask("What is swimming?", "pool", memory_id=A)
    reopened = service(rag.settings.db)
    assert "cramps" in reopened.ask("And the risks?", memory_id=A)["answer"]
    assert "fatigue" in reopened.ask("What are its risks?", first["conversation_id"], memory_id=A)["answer"]
    assert "cramps" in reopened.ask("What are its risks?", "pool", memory_id=A)["answer"]
    assert "fatigue" in reopened.ask("What are its risks?", second["conversation_id"], memory_id=A)["answer"]


def test_memory_recall_does_not_call_models(rag):
    rag.ask("What is cycling?", memory_id=A)
    with patch.object(rag.encoder, "encode", side_effect=AssertionError), \
            patch("rag_core.answers.httpx.post", side_effect=AssertionError):
        assert "What is cycling?" in rag.ask("What was my last question?", "next", memory_id=A)["answer"]
        repeat = rag.ask("Repeat your last answer", "next", memory_id=A)
        assert "physical exercise" in repeat["answer"] and repeat["sources"]
        assert MODE.get() == "memory"
    assert "fatigue" in rag.ask("What about its risks?", "next", memory_id=A)["answer"]


def test_comparison_and_recap(rag):
    rag.ask("What is cycling?", "thread", memory_id=A)
    rag.ask("What is swimming?", "thread", memory_id=A)
    result = rag.ask("Compare them", "thread", memory_id=A)
    assert MODE.get() == "comparison"
    assert "physical exercise" in result["answer"] and "water exercise" in result["answer"]
    recap = rag.ask("What did we discuss?", memory_id=A)
    assert "cycling" in recap["answer"] and "swimming" in recap["answer"] and not recap["sources"]


def test_list_context_across_chats(rag):
    rag.ingest("brief.txt", b"Functional requirements\n- Upload files.\n- Delete files.\n"
               b"Non-functional requirements\n- Keep backups.")
    rag.ask("List functional requirements", memory_id=A)
    assert "Delete files" in rag.ask("What was the second one?", memory_id=A)["answer"]
    result = rag.ask("And what about non-functional?", memory_id=A)
    assert "Keep backups" in result["answer"] and "Upload files" not in result["answer"]


def test_memory_scope_owner_and_clear(rag):
    version = rag.index.version()
    with TestClient(create_app(rag)) as api:
        token = {"memory_id": A}
        first = api.post("/chat", json={**token, "question": "What is cycling?"}).json()
        query = {"conversation_id": first["conversation_id"], "question": "What are its risks?"}
        for extra in [{"memory_id": B}, {}, {**token, "filters": {"page_from": 1}}]:
            response = api.post("/ask", json={**query, **extra})
            assert response.headers["X-Answer-Mode"] == "clarify"
        history = api.post("/memory/history", json=token).json()
        assert len(history) == 1 and history[0]["sources"] == first["sources"]
        assert "subject" not in history[0] and "memory_id" not in history[0]
        api.post("/chat", json={"memory_id": B, "question": "What is swimming?"})
        assert api.post("/memory/clear", json=token).status_code == 204
        assert api.post("/memory/history", json=token).json() == []
        assert api.post("/memory/history", json={**token, "filters": {"page_from": 1}}).json() == []
        assert api.post("/memory/history", json={"memory_id": B}).json()[-1]["question"] == "What is swimming?"
        assert api.post("/chat", json={**token, **query}).headers["X-Answer-Mode"] == "clarify"
        for path in ("/memory/history", "/memory/clear", "/chat"):
            assert api.post(path, json={"memory_id": "invalid", "question": "test"}).status_code == 422
    assert rag.index.version() == version


def test_retention_and_library_changes(rag):
    rag.ask("What is cycling?", "sticky", memory_id=A)
    rag.cache.clear()
    rag.ingest("extra.txt", b"The archive opens every Friday.")
    assert "fatigue" in rag.ask("What are its risks?", "sticky", memory_id=A)["answer"]
    for i in range(MAX_TURNS + 1):
        rag.ask("What is swimming?", str(i), memory_id=B)
    assert len(rag.history(B)) == MAX_TURNS
    assert rag.history(B)[0]["conversation_id"] == "1"
    with closing(rag.index.connect()) as db:
        assert not db.execute("SELECT 1 FROM conversation_turns WHERE owner IN (?,?)", (A, B)).fetchone()
    rag.delete(rag.list_documents()[0]["document_id"])
    assert not rag.history(A) and not rag.history(B)
    assert not rag.ask("What about its risks?", "sticky", memory_id=A)["sources"]


def test_unkeyed_session_does_not_persist(rag):
    reply = rag.ask("What is cycling?", "temporary")
    reply["sources"].clear()
    assert rag.ask("Repeat that", "temporary")["sources"]
    assert not service(rag.settings.db).ask("What about its risks?", "temporary")["sources"]
    with closing(rag.index.connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM conversation_turns").fetchone()[0] == 0


def test_failed_followup_never_supplies_missing_evidence(rag):
    rag.ask("What is cycling?", memory_id=A)
    assert rag.ask("What about its cancellation fee?", memory_id=A)["answer"] == UNKNOWN
    assert "fatigue" in rag.ask("What about its risks?", memory_id=A)["answer"]
