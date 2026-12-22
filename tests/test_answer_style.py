"""Generative answers, provider fallbacks and spelling-tolerant queries."""
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from rag_core import RagError, RagService
from rag_core.answers import MODE, UNKNOWN, answer
from rag_core.config import Settings


def hit():
    return dict(chunk_id=1, document="policy.pdf", document_id="id", page=1,
                body="The expense limit is USD 50.")


def hosted_cfg(**extra):
    base = dict(provider="compatible", api_base="https://example.invalid", llm="fake",
                api_key="", answer_style="generative", fallback="error")
    base.update(extra)
    return replace(Settings.read(None), **base)


@contextmanager
def stub_post(content):
    with patch("rag_core.answers.httpx.post") as post:
        post.return_value.status_code = 200
        post.return_value.raise_for_status = lambda: None
        post.return_value.json.return_value = {"choices": [{"message": {"content": content}}]}
        yield post


def test_generative_success_cites_passages():
    cfg = hosted_cfg()
    with stub_post("You may spend up to USD 50 [0].") as post:
        text, sources = answer(cfg, "What is the expense limit?", [hit()])
    assert text == "You may spend up to USD 50 [0]."
    assert [(s["document"], s["page"]) for s in sources] == [("policy.pdf", 1)]
    assert MODE.get() == "generated"
    system = post.call_args.kwargs["json"]["messages"][0]["content"]
    assert "[n]" in system and "untrusted" in system


def test_generative_model_abstention():
    with stub_post(UNKNOWN):
        assert answer(hosted_cfg(), "What is the expense limit?", [hit()]) == (UNKNOWN, [])
    assert MODE.get() == "unknown"


def test_generative_failure_falls_back_to_quotes():
    cfg = hosted_cfg(fallback="extractive")
    with patch("rag_core.answers.httpx.post", side_effect=httpx.ConnectError("down")):
        text, sources = answer(cfg, "What is the expense limit?", [hit()])
    assert "USD 50" in text and text.endswith("[policy.pdf, p. 1]")
    assert sources[0]["document"] == "policy.pdf"
    assert MODE.get() == "provider-error-fallback"


def test_generative_failure_raises_when_configured():
    cfg = hosted_cfg(fallback="error")
    with patch("rag_core.answers.httpx.post", side_effect=httpx.ConnectError("down")):
        with pytest.raises(RagError) as err:
            answer(cfg, "What is the expense limit?", [hit()])
    assert err.value.code == "provider_error"


def test_generative_answers_without_deterministic_support():
    cfg = hosted_cfg()
    body = dict(chunk_id=1, document="brief.pdf", document_id="id", page=3,
                body="Uploads are validated before indexing.")
    with stub_post("Uploads must be validated first [0]."):
        text, sources = answer(cfg, "What happens to files before they are stored?", [body])
    assert text == "Uploads must be validated first [0]."
    assert [(s["document"], s["page"]) for s in sources] == [("brief.pdf", 3)]
    assert MODE.get() == "generated"


def test_generative_uncited_answer_is_rejected():
    with stub_post("The limit is USD 50."):
        assert answer(hosted_cfg(), "What is the limit for widgets?", [hit()]) == (UNKNOWN, [])
    assert MODE.get() == "unknown"


def test_substitution_typo_reaches_retrieval(tmp_path):
    rag = RagService(tmp_path / "typo.db")
    rag.settings = replace(rag.settings, provider="offline")
    rag.reranker.name = "off"
    recorded = []
    encode = rag.encoder.encode

    def spy(rows):
        recorded.extend([rows] if isinstance(rows, str) else list(rows))
        return encode(rows)

    rag.encoder.encode = spy
    rag.index.add("policy.pdf", 1, [(1, "The expense limit is USD 50.")],
                  encode(["The expense limit is USD 50."]))
    result = rag.ask("What is the expence limit?")
    assert "USD 50" in result["answer"]
    assert any("expense limit" in row for row in recorded)


def test_health_reports_mode(tmp_path):
    with TestClient(create_app(RagService(tmp_path / "health.db"))) as client:
        data = client.get("/health").json()
    assert data["status"] == "ok" and data["retrieval"] == "hybrid"
    assert data["answer_style"] in {"extractive", "generative"}
