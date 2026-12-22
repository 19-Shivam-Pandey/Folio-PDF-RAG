"""Independent assertions for the handoff scenarios, with isolated databases."""
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from rag_core import RagService
from rag_core.answers import UNKNOWN, answer
from rag_core.config import Settings
from rag_core.ingest import chunks

LOAN = "What is the standard laptop loan period?"
NIGHT = "How much is the hotel reimbursement limit per night?"
CLAIMS = "When should you submit travel expense claims?"
COMBINED = "What is the standard laptop loan period, and when should you submit travel expense claims?"
DOGS = "What is the office pet policy for dogs?"


def test_handoff_api(tmp_path):
    """Exercise the same two-library sequence plus real source lookup and a restart."""
    db = tmp_path / "handoff.sqlite3"
    service = RagService(db)
    service.settings = replace(service.settings, provider="offline")
    docs = {}

    with TestClient(create_app(service)) as client:
        def upload(name):
            content = client.get("/samples/" + name)
            assert content.status_code == 200 and content.content.startswith(b"%PDF-")
            result = client.post("/documents", files={"file": (name, content.content, "application/pdf")})
            assert result.status_code == 201, result.text
            info = result.json()
            assert info["status"] == "indexed" and info["filename"] == name
            docs[name] = info["document_id"]

        def ask(question, *expected):
            result = client.post("/chat", json={"question": question})
            assert result.status_code == 200
            body = result.json()
            assert body["conversation_id"]
            if not expected:
                assert body["answer"] == UNKNOWN and body["sources"] == []
                return
            assert len(body["sources"]) == len(expected)
            for name, page, fact in expected:
                ref, = [s for s in body["sources"] if s["document"] == name and s["page"] == page]
                assert ref["document_id"] == docs[name]
                chunks_response = client.get(f"/documents/{docs[name]}/chunks")
                assert chunks_response.status_code == 200
                data = chunks_response.json()
                assert data["total"] == len(data["items"]) == 2
                chunk, = [c for c in data["items"] if c["chunk_id"] == ref["chunk_id"]]
                assert chunk["page"] == page and fact in " ".join(chunk["text"].split())
                assert any(fact in line and line.endswith(f"[{name}, p. {page}]")
                           for line in body["answer"].splitlines())

        loan = ("equipment.pdf", 1, "21 days")
        night = ("travel.pdf", 2, "USD 180")
        deadline = ("expenses.pdf", 1, "14 calendar days")
        assert client.get("/health").status_code == 200
        assert client.get("/documents/nope/chunks").status_code == 404
        ask(LOAN)
        upload("equipment.pdf")
        upload("travel.pdf")
        assert len(client.get("/documents").json()) == 2
        ask(LOAN, loan)
        ask(NIGHT, night)
        # No expense policy was uploaded in the two-document smoke scenario.
        ask(CLAIMS)
        ask(DOGS)
        for bad in [{"question": ""}, {}]:
            assert client.post("/chat", json=bad).status_code == 422
        for data in [b"%PDF-1.7 garbage", b""]:
            result = client.post("/documents", files={"file": ("bad.pdf", data, "application/pdf")})
            assert result.status_code == 400 and result.json()["code"] == "invalid_pdf"
        assert client.get("/nope").status_code == 404
        upload("expenses.pdf")
        assert len(client.get("/documents").json()) == 3
        ask(LOAN, loan)
        ask(NIGHT, night)
        ask("What is the hotel reimbursement limit?", night)
        ask(CLAIMS, deadline)
        ask("When does finance pay approved claims?", ("expenses.pdf", 2, "Friday"))
        ask(COMBINED, loan, deadline)
        ask(DOGS)
        route = "/documents/" + docs["equipment.pdf"]
        assert client.delete(route).status_code == 204
        assert client.delete(route).status_code == 404
        assert client.get(route + "/chunks").status_code == 404
        ask(LOAN)
        ask(COMBINED, deadline)
        ask(CLAIMS, deadline)

    with TestClient(create_app(RagService(db))) as reopened:
        assert reopened.get(route + "/chunks").status_code == 404
        response = reopened.get("/documents/" + docs["expenses.pdf"] + "/chunks")
        assert response.status_code == 200 and response.json()["total"] == 2


@pytest.mark.parametrize("question,text,expected", [
    ("When is the refund limit?", "The refund limit is USD 95 per order.", UNKNOWN),
    ("What is the refund limit?", "The refund limit is\nUSD 95 per order.", "USD 95 per order."),
    ("What is the refund limit?", "Example. " * 105 + "The refund limit is USD 95 per order.",
     "USD 95 per order."),
], ids=["price-is-not-a-date", "wrapped-amount", "amount-at-chunk-boundary"])
def test_grounding_edges(question, text, expected):
    candidates = [dict(document="test.pdf", document_id="fixture", page=3, chunk_id=i, body=body)
                  for i, body in enumerate(chunks(text), start=1)]
    result, sources = answer(replace(Settings.read(None), provider="offline"), question, candidates)
    if expected == UNKNOWN:
        assert result == UNKNOWN and not sources
    else:
        assert expected in result and result.endswith("[test.pdf, p. 3]")
        assert len(sources) == 1 and sources[0]["page"] == 3
        chunk = candidates[sources[0]["chunk_id"] - 1]
        assert expected in " ".join(chunk["body"].split())
