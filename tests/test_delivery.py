"""Validate the public instructions and failures without reaching any provider."""
from dataclasses import replace
import json
from pathlib import Path
import re

from fastapi.testclient import TestClient
import pytest

from app.main import create_app
from rag_core import RagService
from rag_core.answers import UNKNOWN
from rag_core._qwen_weights import SHA256

ROOT = Path(__file__).resolve().parents[1]


def test_documentation_links_and_config():
    for doc in (ROOT / "README.md", *ROOT.glob("docs/*.md"), ROOT / "samples/questions.md"):
        text = doc.read_text(encoding="utf8")
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if not link.startswith(("http://", "https://")):
                assert (doc.parent / link).is_file(), link
    readme = (ROOT / "README.md").read_text(encoding="utf8")
    assert SHA256 in readme and UNKNOWN in readme
    for name in ("RAG_DB_PATH", "RAG_EMBED_MODEL", "RAG_LLM_MODEL", "RAG_PROVIDER",
                 "RAG_MIN_SCORE", "RAG_TOP_K"):
        assert name in readme
    schema = create_app().openapi()["paths"]
    assert set(schema["/documents"]) == {"post", "get"}
    assert "delete" in schema["/documents/{document_id}"]
    assert "get" in schema["/documents/{document_id}/chunks"]
    assert "post" in schema["/chat"]


def test_readme_api_examples(tmp_path):
    """Use actual MiniLM. Only substitute the server-generated document ID."""
    readme = (ROOT / "README.md").read_text(encoding="utf8")
    doc, chat, unknown = [json.loads(x) for x in re.findall(r"```json\n(.*?)\n```", readme, re.S)]
    service = RagService(tmp_path / "readme.sqlite3")
    service.settings = replace(service.settings, provider="offline")
    with TestClient(create_app(service)) as client:
        sample = (ROOT / "samples/travel.pdf").read_bytes()
        response = client.post("/documents", files={"file": ("travel.pdf", sample, "application/pdf")})
        assert response.status_code == 201
        doc["document_id"] = chat["sources"][0]["document_id"] = response.json()["document_id"]
        assert response.json() == doc
        assert client.get("/documents").json() == [doc]
        q = {"question": "What is the hotel reimbursement limit?", "conversation_id": "demo"}
        assert client.post("/chat", json=q).json() == chat
        path = "/documents/" + doc["document_id"]
        assert client.get(path + "/chunks").json()["total"] == doc["chunks"]
        assert client.delete(path).status_code == 204
        assert client.post("/chat", json=q).json() == unknown


@pytest.mark.parametrize("failure", ["embedding", "index"])
def test_service_errors_are_safe(tmp_path, failure):
    service = RagService(tmp_path / "failure.sqlite3")
    if failure == "embedding":
        # An existing directory with no weights must not fall through to a Hub lookup.
        service.encoder.name = str(tmp_path)
    else:
        service.index.path = tmp_path / "absent-directory" / "missing.sqlite3"
    with TestClient(create_app(service)) as client:
        if failure == "embedding":
            sample = (ROOT / "samples/travel.pdf").read_bytes()
            response = client.post("/documents", files={"file": ("travel.pdf", sample, "application/pdf")})
        else:
            response = client.get("/documents")
        assert response.status_code == 503
        assert response.json()["code"] == failure + "_error"
        assert str(tmp_path) not in response.text
        if failure == "embedding":
            assert client.get("/documents").json() == []
