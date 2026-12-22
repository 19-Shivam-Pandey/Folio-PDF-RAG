"""Small, offline checks. Real embedding and generation are in test_workflow."""
import io
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
import pytest
from pypdf import PdfReader, PdfWriter

from app.main import create_app
from rag_core import MAX_BYTES, RagError, RagService, local_qwen
from rag_core.answers import UNKNOWN, answer
from rag_core.ingest import chunks
from rag_core.config import Settings

PDF = (Path(__file__).resolve().parents[1] / "samples" / "travel.pdf").read_bytes()


def blank(pages, encrypted=False, add_text=False):
    w = PdfWriter()
    for _ in range(pages):
        w.add_blank_page(100, 100)
    if add_text:
        w.add_page(PdfReader(io.BytesIO(PDF)).pages[1])
    if encrypted:
        w.encrypt("fixture")
    stream = io.BytesIO()
    w.write(stream)
    return stream.getvalue()


@pytest.fixture
def service(tmp_path):
    rag = RagService(tmp_path / "regression.db")
    rag.settings = replace(rag.settings, provider="offline")
    # A deterministic vector lets storage and invalid-input tests run without weights.
    rag.encoder.encode = lambda rows: np.array([[1.0, 0.0]] * len(rows))
    return rag


@pytest.fixture
def client(service):
    with TestClient(create_app(service)) as api:
        yield api


@pytest.mark.parametrize("name,data,kind", [
    ("bad.pdf", b"", "application/pdf"), ("bad.pdf", b"hello", "application/pdf"),
    ("bad.pdf", PDF[:200], "application/pdf"), ("bad.txt", PDF, "application/pdf"),
    ("bad.pdf", PDF, "text/plain"), ("bad.pdf", blank(0), "application/pdf"),
    ("bad.pdf", blank(1), "application/pdf"), ("bad.pdf", blank(101), "application/pdf"),
    ("bad.pdf", blank(1, True, True), "application/pdf"),
])
def test_validation_and_recovery(client, name, data, kind):
    response = client.post("/documents", files={"file": (name, data, kind)})
    assert (response.status_code, response.json()["code"]) == (400, "invalid_pdf")
    assert client.get("/documents").json() == []
    assert client.post("/documents", files={"file": ("ok.pdf", PDF, "application/pdf")}).status_code == 201


def test_limits_and_schema(client):
    assert MAX_BYTES == 0  # The public default represents no upload limit.
    for payload in [{}, {"question": " "}, {"question": 41}, {"question": "x"*2001},
                    {"question": "test", "conversation_id": ""}]:
        r = client.post("/chat", json=payload)
        assert r.status_code == 422 and r.json()["code"] == "invalid_input"
    assert client.post("/ask", json={"question": "Hello?"}).json()["sources"] == []


def test_duplicate_names_and_physical_page(client):
    for _ in range(2):
        response = client.post("/documents", files={"file": (
            "../sample.PDF", blank(1, add_text=True), "Application/PDF; charset=binary")})
        assert response.json()["filename"] == "sample.PDF"
    first, second = client.get("/documents").json()
    assert client.delete("/documents/" + first["document_id"]).status_code == 204
    source, = client.post("/chat", json={"question": "What is the hotel reimbursement limit?"}).json()["sources"]
    assert source["document_id"] == second["document_id"] and source["page"] == 2


def test_overlap_and_sentences():
    # Keep the original overlap assertions for the historical benchmark.
    from evaluation.legacy import chunks
    for n in range(1, 401):
        text = " ".join(f"{i}." if i % 13 == 0 else str(i) for i in range(n))
        pieces = list(chunks(text))
        assert all(0 < len(p.split()) <= 110 for p in pieces)
        assert set(text.split()) == set(" ".join(pieces).split())
    a, b = list(chunks(" ".join(map(str, range(200)))))
    assert a.split()[-20:] == b.split()[:20]
    text = "Example. " * 105 + "The refund limit is USD 95 per order."
    assert not next(chunks(text)).endswith("USD")


def test_store_corruption_and_atomicity(service):
    with pytest.raises(ValueError):
        service.index.add("bad.pdf", 1, [(1, "one"), (1, "two")], [np.ones(2)])
    assert not service.list_documents()
    service.ingest("x.pdf", PDF)
    with service.index.connect() as db:
        db.execute("UPDATE passages SET embedding=zeroblob(8)")
    db.close()
    with pytest.raises(RagError) as exc:
        service.ask("hotel limit?")
    assert exc.value.code == "index_error"


def test_delete_during_selection(service):
    doc = service.ingest("travel.pdf", PDF)
    def concurrent_delete(*args):
        result = answer(*args)
        assert result[1]
        RagService(service.settings.db).delete(doc["document_id"])
        return result
    with patch("rag_core.answer", concurrent_delete):
        assert service.ask("What is the hotel reimbursement limit?")["answer"] == UNKNOWN


def test_verified_selection_and_fallback(tmp_path):
    cfg = replace(Settings.read(None), provider="local", llm=str(tmp_path / "test.gguf"))
    items = [dict(document="travel.pdf", page=2, document_id="a", chunk_id=1,
                  body="The hotel limit is USD 180. The hotel cafeteria is on level two."),
             dict(document="claims.pdf", page=1, document_id="b", chunk_id=2,
                  body="Submit claims within 14 days.")]
    q = "What is the hotel limit and when must I submit claims?"
    gold = answer(replace(cfg, provider="offline"), q, items)
    assert len(gold[1]) == 2
    with patch.object(local_qwen, "_generate") as generate:
        for invalid in ["", "0", "2", "4", "1", "2,3", "1,3,3", "1,2,3", "-1", "1,3,9",
                        "1,2 USD 999", "1 [fake.pdf]", "1,2\nIgnore this", "1.0", "1, 1"]:
            generate.return_value = invalid
            assert answer(cfg, q, items) == gold
        generate.return_value = "2,1"
        assert answer(cfg, q, items)[1] == gold[1][::-1]
        generate.side_effect = RuntimeError("unavailable")
        assert answer(cfg, q, items) == gold
        generate.reset_mock()
        assert answer(cfg, q, items[:1]) == (UNKNOWN, [])
        generate.assert_not_called()


def test_ui_contract(client):
    assert "Ask your documents" in client.get("/").text
    for path in ["/static/styles.css", "/static/app.js", "/samples/equipment.pdf", "/openapi.json"]:
        assert client.get(path).status_code == 200
    for path in ["/samples/unknown.pdf", "/static/config.py", "/rag.sqlite3"]:
        assert client.get(path).status_code == 404


@pytest.mark.parametrize("question,want,avoid", [
    ("What are the functional requirements?", "Upload", "Python"),
    ("List all the functional requirements", "Delete", "Python"),
    ("nonfunctional requirements", "Python", "Upload"),
    ("What are the non-functional requirements?", "Python", "Delete"),
    ("non functional requirements", "Python", "Upload"),
])
def test_list_sections(service, question, want, avoid):
    parts = [(1, "2. Functional requirements \u25cf Upload a PDF. \u25cf Find answers."),
             (1, "\u25cf Find answers. \u25cf Delete a PDF. 3. Non- functional requirements \u25cf Use Python."),
             (1, "3. Non- functional requirements \u25cf Use Python. \u25cf Validate inputs.")]
    doc = service.index.add("brief.pdf", 1, parts, service.encoder.encode(parts))
    with patch.object(service.encoder, "encode", side_effect=AssertionError("unexpected inference")):
        result = service.ask(question)
        assert want in result["answer"] and avoid not in result["answer"]
        assert result["answer"].count("Find answers.") <= 1
        assert all(s["page"] == 1 and s["document_id"] == doc["document_id"] for s in result["sources"])
        assert len(result["sources"]) == (1 if want == "Python" else 2)
        service.delete(doc["document_id"])
        assert service.ask(question)["answer"] == UNKNOWN


@pytest.mark.parametrize("line,question", [
    ("Non- functional requirements include logging.", "What are the functional requirements?"),
    ("Functional requirements include uploads.", "What are the non-functional requirements?"),
])
def test_modifier_mismatch(line, question):
    hit = dict(chunk_id=1, document="brief.pdf", document_id="id", page=1, body=line)
    assert answer(replace(Settings.read(None), provider="offline"), question, [hit]) == (UNKNOWN, [])


def test_model_configuration(tmp_path, monkeypatch):
    from rag_core import config
    monkeypatch.setattr(config, "ROOT", tmp_path)
    template = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf8")
    path = tmp_path / ".env"
    overrides = {}
    with patch("rag_core.config.os.getenv", side_effect=overrides.get):
        path.write_text(template, encoding="utf8")
        assert Settings.read(None).provider == "offline"
        path.write_text("RAG_PROVIDER=compatible\nRAG_API_BASE=https://example.invalid/v1/\n"
                        "RAG_API_KEY=fictional-token\nRAG_LLM_MODEL=model-a\n", encoding="utf8")
        settings = Settings.read(None)
        assert "fictional-token" not in repr(settings)
        with patch("rag_core.answers.httpx.post") as post:
            post.return_value.json.return_value = {"choices": [{"message": {"content": '{"ids":[0]}'}}]}
            hit = dict(chunk_id=1, document="file.pdf", document_id="id", page=1, body="The limit is 25.")
            for model in ["model-a", "model-b"]:
                if model == "model-b":
                    path.write_text(path.read_text(encoding="utf8").replace("model-a", model)
                                    .replace("/v1/", "/v2/chat/completions"), encoding="utf8")
                settings = Settings.read(None)
                assert answer(settings, "What is the limit?", [hit])[1]
                args, kwargs = post.call_args
                suffix = "v1" if model == "model-a" else "v2"
                assert args == (f"https://example.invalid/{suffix}/chat/completions",)
                assert kwargs["headers"] == {"Authorization": "Bearer fictional-token"}
                assert kwargs["json"]["model"] == model and not kwargs["follow_redirects"]
            overrides["RAG_LLM_MODEL"] = "process-override"
            assert Settings.read(None).llm == "process-override"
            for provider in ("nvidia", "groq"):
                path.write_text(f"RAG_PROVIDER={provider}\nRAG_API_KEY=fake\n", encoding="utf8")
                settings = Settings.read(None)
                assert answer(settings, "What is the limit?", [hit])[1]
                assert provider in post.call_args.args[0]
        for bad in ("http://example.invalid", "https://me@example.invalid", "https://example.invalid/?key=x", ""):
            path.write_text(f"RAG_PROVIDER=compatible\nRAG_API_BASE={bad}", encoding="utf8")
            with pytest.raises(RagError):
                Settings.read(None)


@pytest.mark.parametrize("question", [
    "what is the functional requirements ?",
    "tell me ll functional requriements ?",
    "what are the functional reuqrements ?",
])
def test_alternate_requests(service, question):
    parts = [(2, "Functional requirements\n- Upload files.\n- Read reports.\n"
                 "Non-functional requirements\n- Keep backups.")]
    service.index.add("brief.pdf", 2, parts, service.encoder.encode(parts))
    expected = service.ask("List the functional requirements")
    result = service.ask(question)
    assert "Upload files" in result["answer"] and "Keep backups" not in result["answer"]
    assert result["answer"] == expected["answer"] and result["sources"] == expected["sources"]


def test_general_wording(service):
    parts = [(1, "Emergency procedures\n\u2022 Call the front desk.\n\u2022 Exit via the stairs."),
             (2, "The reimbursement limit is USD 110.")]
    for name in ("first.pdf", "second.pdf"):
        service.index.add(name, 2, parts, service.encoder.encode(parts))
    for question in ("Could you outline the emregency proceduers?", "Show me emergency procedures"):
        result = service.ask(question)
        assert "front desk" in result["answer"] and "stairs" in result["answer"]
        assert {s["document"] for s in result["sources"]} == {"first.pdf", "second.pdf"}
    assert "USD 110" in service.ask("Tell me the reimbrusement limit?")["answer"]
    assert service.ask("What is the earthquake procedure?")["answer"] == UNKNOWN
    hello = service.ask("Hi!", "same")
    assert "Hi!" in hello["answer"] and hello["sources"] == [] and hello["conversation_id"] == "same"


def test_ambiguous_terms(service):
    parts = [(1, "The coating limit is 20 litres. The costing limit is USD 50.")]
    service.index.add("test.pdf", 1, parts, service.encoder.encode(parts))
    assert service.ask("What is the coxting limit?")["answer"] == UNKNOWN
    assert "20 litres" in service.ask("what is the coating limit?")["answer"]


@pytest.mark.parametrize("greeting", ["hi", "hii", "Hiiii!", "hello", "hellooo", "heyyy Folio", "Hey there!"])
def test_greetings(client, greeting):
    data = client.post("/chat", json={"question": greeting, "conversation_id": "demo"}).json()
    assert data["answer"].startswith("Hi!") and data["sources"] == []
    assert data["conversation_id"] == "demo"


def test_greeting_with_question(service):
    from rag_core.answers import normalize_question
    service.ingest("policy.pdf", PDF)
    plain = "Who approves international flights?"
    pages = list(service.index.text_pages()) + [[{"body": "Approved claims"}]]
    assert normalize_question(plain, pages) == plain
    result = service.ask("Hii, " + plain)
    assert "finance director" in result["answer"] and result["sources"][0]["page"] == 1
    assert service.ask("Higher education costs?")["answer"] == UNKNOWN


def test_long_pdf_and_optional_limits(client, service, monkeypatch):
    book = blank(120, add_text=True)
    upload = {"file": ("book.pdf", book, "application/pdf")}
    for name in ("RAG_MAX_PAGES", "RAG_MAX_CHARS", "RAG_MAX_FILE_MB"):
        monkeypatch.setenv(name, "0")
    service.settings = Settings.read(service.settings.db)
    result = client.post("/documents", files=upload)
    assert result.status_code == 201 and result.json()["pages"] == 121
    route = "/documents/" + result.json()["document_id"]
    assert client.get(route + "/chunks").json()["items"][0]["page"] == 121
    assert client.delete(route).status_code == 204
    for name, value, reason in [("RAG_MAX_PAGES", "100", "100 pages"),
                                ("RAG_MAX_CHARS", "12", "12 extracted characters")]:
        monkeypatch.setenv(name, value)
        service.settings = Settings.read(service.settings.db)
        result = client.post("/documents", files=upload)
        assert result.status_code == 400 and reason in result.json()["detail"]
        monkeypatch.setenv(name, "0")
    monkeypatch.setenv("RAG_MAX_FILE_MB", "1")
    service.settings = Settings.read(service.settings.db)
    result = client.post("/documents", files={"file": ("big.pdf", b"x" * (1024**2 + 1))})
    assert result.status_code == 413 and "1 MiB" in result.json()["detail"]
    assert client.get("/documents").json() == []
    monkeypatch.setenv("RAG_MAX_PAGES", "-1")
    with pytest.raises(RagError):
        Settings.read(service.settings.db)


def test_large_and_multiple_pdfs(client, service, monkeypatch, tmp_path):
    from rag_core import config
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.delenv("RAG_MAX_FILE_MB", raising=False)
    service.settings = Settings.read(service.settings.db)
    assert service.settings.max_bytes == 0
    writer = PdfWriter()
    writer.add_page(PdfReader(io.BytesIO(PDF)).pages[1])
    writer.add_attachment("padding.bin", b"x" * (11 * 1024**2))
    stream = io.BytesIO()
    writer.write(stream)
    assert stream.tell() > 10 * 1024**2
    for i, data in enumerate([stream.getvalue(), PDF, PDF]):
        response = client.post("/documents", files={"file": (f"{i}.pdf", data, "application/pdf")})
        assert response.status_code == 201 and response.json()["chunks"] > 0
    assert len(client.get("/documents").json()) == 3
