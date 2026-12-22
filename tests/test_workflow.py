"""HTTP integration with real PDF extraction, MiniLM and optionally Qwen."""
from contextlib import closing
from dataclasses import replace
from pathlib import Path
import os
import sqlite3

from fastapi.testclient import TestClient
import pytest

from app.main import create_app
from rag_core import RagService, local_qwen
from rag_core.answers import UNKNOWN

HOTEL = "What is the hotel reimbursement limit?"
BOTH = "What is the hotel reimbursement limit and when must I submit travel expense claims?"
HOTEL_SOURCE = ("travel.pdf", 2, "USD 180")
CLAIM_SOURCE = ("expenses.pdf", 1, "14 calendar days")
CASES = [
    (HOTEL, [HOTEL_SOURCE]),
    (BOTH, [HOTEL_SOURCE, CLAIM_SOURCE]),
    ("What is the hotel cancellation fee?", []),
    ("What is the dental allowance?", []),
    ("What is the standard laptop loan period?", [("equipment.pdf", 1, "21 days")]),
    ("When are travel expense claims due?", [CLAIM_SOURCE]),
    ("Where should I return my laptop and charger?", [("equipment.pdf", 2, "level three")]),
]


def ask(client, question, expected):
    response = client.post("/chat", json={"question": question, "conversation_id": "qa"})
    assert response.status_code == 200
    result = response.json()
    assert set(result) == {"answer", "sources", "conversation_id"}
    assert result["conversation_id"] == "qa"
    assert (result["answer"] != UNKNOWN) == bool(expected)
    sources = result["sources"]
    assert sorted((s["document"], s["page"]) for s in sources) == sorted(
        (name, page) for name, page, _ in expected)
    for name, page, fact in expected:
        src = next(s for s in sources if s["document"] == name and s["page"] == page)
        chunks = client.get(f"/documents/{src['document_id']}/chunks").json()
        item = next(c for c in chunks["items"] if c["chunk_id"] == src["chunk_id"])
        assert item["page"] == page and chunks["total"] == len(chunks["items"])
        line = next(line for line in result["answer"].splitlines()
                    if line.endswith(f"[{name}, p. {page}]") and fact in line)
        assert line.rsplit(" [", 1)[0] in " ".join(item["text"].split())


@pytest.mark.parametrize("mode", ["offline", "local"])
def test_policy_workflow(tmp_path, mode, monkeypatch):
    weights = os.getenv("QWEN_TEST_FILE")
    if mode == "local" and not weights:
        pytest.skip("Supply QWEN_TEST_FILE for the optional real local model run")
    if mode == "local":
        assert Path(weights).is_file()
    path = tmp_path / "workflow.db"
    service = RagService(path)
    service.settings = replace(service.settings, provider=mode, llm=weights or "")
    # Observe real decoding without modifying the reply or selection.
    outcomes = []
    validate = local_qwen._validate

    def observe(*args):
        selected = validate(*args)
        outcomes.append(bool(selected))
        return selected

    monkeypatch.setattr(local_qwen, "_validate", observe)
    with TestClient(create_app(service)) as client:
        assert client.get("/health").json()["provider"] == mode
        ask(client, HOTEL, [])
        bad = client.post("/documents", files={"file": ("bad.pdf", b"%PDF-bad", "application/pdf")})
        assert bad.status_code == 400 and client.get("/documents").json() == []
        for name in ["equipment.pdf", "expenses.pdf", "travel.pdf"]:
            sample = client.get("/samples/" + name)
            assert sample.content.startswith(b"%PDF-")
            result = client.post("/documents", files={"file": (name, sample.content, "application/pdf")})
            assert result.status_code == 201, result.text
            doc = result.json()
            assert doc["pages"] == 2 and doc["status"] == "indexed" and doc["filename"] == name
        documents = client.get("/documents").json()
        assert len(documents) == 3
        for question, expected in CASES:
            ask(client, question, expected)
        if mode == "offline":
            for question, expected in [
                ("Where is the hotel reimbursement limit?", []),
                ("Why is the hotel reimbursement limit USD 180?", []),
                ("When is the hotel reimbursement limit?", []),
                ("How much is a laptop?", []),
                ("How many laptops?", []),
                ("How many travel expense claims can I submit?", []),
                ("Where should I submit travel expense claims?", []),
                ("How many days do I have to submit travel expense claims?", [CLAIM_SOURCE]),
                ("How much does a lost laptop cost?", []),
                ("What is the hotel reimbursement limit and the laptop loan period?",
                 [HOTEL_SOURCE, ("equipment.pdf", 1, "21 days")]),
                ("Who approves international flights?", [("travel.pdf", 1, "finance director")]),
                ("How long is the standard laptop loan period?", [("equipment.pdf", 1, "21 days")]),
                ("What is the deadline for travel expense claims?", [CLAIM_SOURCE]),
                ("When does finance pay approved claims?", [("expenses.pdf", 2, "Friday")]),
                ("How much is the hotel reimbursement limit?", [HOTEL_SOURCE]),
            ]:
                ask(client, question, expected)
        if mode == "local":
            print("Qwen verified selections", sum(outcomes), "of", len(outcomes))
            assert len(outcomes) == 5 and any(outcomes), "Fallback alone does not prove local generation"
        else:
            assert not outcomes
        route = "/documents/" + doc["document_id"]
        assert client.delete(route).status_code == 204
        assert client.delete(route).status_code == 404
        assert client.get(route + "/chunks").status_code == 404
        ask(client, HOTEL, [])
        ask(client, BOTH, [CLAIM_SOURCE])
        partial = client.post("/chat", json={"question": BOTH}).json()
        assert "Part 1." in partial["answer"] and UNKNOWN in partial["answer"]
        assert "USD 180" not in partial["answer"]
        with closing(sqlite3.connect(path)) as db:
            assert not db.execute("SELECT 1 FROM passages WHERE document_id=?",
                                  (doc["document_id"],)).fetchone()
    reopened = RagService(path)
    reopened.settings = replace(reopened.settings, provider="offline")
    with TestClient(create_app(reopened)) as client:
        assert client.get("/documents").json() == documents[:2]
        ask(client, HOTEL, [])
        ask(client, CASES[4][0], CASES[4][1])
