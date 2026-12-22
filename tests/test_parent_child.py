"""Exercise recursive segmentation, parent recovery, provenance and isolation."""
from contextlib import closing
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from rag_core import RagError, RagService
from rag_core.answers import UNKNOWN
from rag_core.chunking import load_tokenizer, page_parents
from rag_core.config import DEFAULT_MODEL, Settings
from rag_core.scope import Scope


def count(text):
    return len(load_tokenizer(DEFAULT_MODEL)[0].encode(text, add_special_tokens=False).ids)


def test_hard_sections_and_recursive_windows():
    text = ("# First section\n" + "A short useful sentence. " * 40 +
            "\n\n## Fees\n- The fee is USD 1,250.50.\n- It applies for 14 days.\n"
            "3. Final rules\nPlease call the office.")
    parents = list(page_parents(text, 20, 4, parent_size=60))
    assert len(parents) > 4
    assert {p.title for p in parents} == {"First section", "Fees", "3. Final rules"}
    assert " ".join(text.split()) == " ".join(" ".join(p.text for p in parents).split())
    for parent in parents:
        assert count(parent.text) == parent.tokens <= 60
        assert parent.children[0].start == 0 and parent.children[-1].end == len(parent.text)
        end = 0
        for child in parent.children:
            assert count(parent.text[child.start:child.end]) == child.tokens <= 20
            assert not parent.text[end:child.start].strip()
            assert child.end > end
            end = child.end
    fees = next(p for p in parents if p.title == "Fees")
    assert any("USD 1,250.50" in fees.text[c.start:c.end] for c in fees.children)
    assert "office" not in fees.text


@pytest.fixture
def rag(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_PARENT_SIZE", "96")
    monkeypatch.setenv("RAG_CHUNK_SIZE", "16")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "3")
    service = RagService(tmp_path / "children.db")
    service.settings = replace(service.settings, provider="offline", top_k=1, query_mode="off")
    service.reranker.name = "off"
    service.encoder.encode = lambda lines: np.array([[1., 0.]] * len(lines))
    return service


GUIDE = (b"# Freight\nDeliveries are made by road. Read the invoice before signing. "
         b"The shipping limit is USD 82.\n# Hotel\nThe hotel limit is USD 99.")


@pytest.mark.parametrize("mode", ["off", "weak", "always"])
def test_expand_after_ranking_and_cite_correct_child(rag, mode):
    rag.settings = replace(rag.settings, query_mode=mode)
    with patch.object(rag.encoder, "encode", wraps=rag.encoder.encode) as encode:
        doc = rag.ingest("guide.txt", GUIDE)
        chunks = rag.list_chunks(doc["document_id"])
        assert encode.call_args.args[0] == [c["text"] for c in chunks]
    freight = [c for c in chunks if c["section_heading"] == "Freight"]
    assert len(freight) > 1 and len({c["parent_id"] for c in freight}) == 1
    assert "82" not in freight[0]["text"] and "82" in freight[-1]["text"]
    assert chunks[-1]["parent_id"] != freight[0]["parent_id"]
    hits = list(rag.index.text_pages())[0]
    expanded = rag.index.expand_parents(hits[:len(freight)])
    assert len(expanded) == 1 and "82" in expanded[0]["body"] and "99" not in expanded[0]["body"]
    for row in freight:
        assert row["text"] == expanded[0]["body"][row["start_char"]:row["end_char"]]
        assert row["parent_token_count"] == count(expanded[0]["body"])
    with patch("rag_core.retrieve", return_value=hits[:1]):
        result = rag.ask("What is the shipping limit?", filters={"section_heading": "Freight"})
    assert "USD 82" in result["answer"]
    assert result["sources"] == [dict(document="guide.txt", document_id=doc["document_id"],
                                     page=1, chunk_id=freight[-1]["chunk_id"])]
    assert rag.ask("What is the hotel limit?", filters={"section_heading": "Freight"})["answer"] == UNKNOWN


def test_cross_child_quote_and_delete(rag):
    sentence = ("The maximum shipping limit for invoices approved by the department "
                "after final review by the office and the supervisor is USD 42.")
    doc = rag.ingest("long.txt", sentence.encode())
    rows = rag.list_chunks(doc["document_id"])
    assert len(rows) > 1 and all(sentence not in row["text"] for row in rows)
    result = rag.ask("What is the maximum shipping limit?")
    assert sentence in result["answer"]
    assert [s["chunk_id"] for s in result["sources"]] == [row["chunk_id"] for row in rows]
    assert all(set(s) == {"page", "document", "document_id", "chunk_id"} for s in result["sources"])
    rag.delete(doc["document_id"])
    with closing(rag.index.connect()) as db:
        for table in ("parent_passages", "child_links", "passages", "passage_fts"):
            assert db.execute("SELECT COUNT(*) FROM " + table).fetchone()[0] == 0


def test_ineligible_sibling_never_expands(rag):
    rag.ingest("guide.txt", GUIDE)
    hits = list(rag.index.text_pages())[0]
    with closing(rag.index.connect()) as db, db:
        db.execute("INSERT INTO scan_text VALUES (?,?)", (hits[1]["chunk_id"], '{"preview_only":true}'))
    assert rag.index.expand_parents(hits[:1]) == hits[:1]
    assert rag.index.expand_parents(hits[1:2]) == []
    assert not rag.index.scoped(Scope(page_from=2)).expand_parents(hits)
    assert not rag.index.scoped(Scope(section_heading="Hotel")).expand_parents(hits[:1])
    assert rag.ask("What is the shipping limit?")["answer"] == UNKNOWN


def test_profile_change_and_reopen(rag, monkeypatch):
    doc = rag.ingest("guide.txt", GUIDE)
    rows = rag.list_chunks(doc["document_id"])
    assert RagService(rag.settings.db).list_chunks(doc["document_id"]) == rows
    monkeypatch.setenv("RAG_PARENT_SIZE", "128")
    changed = RagService(rag.settings.db)
    with pytest.raises(RagError) as err:
        changed.ask("What is the shipping limit?")
    assert err.value.code == "reindex_required"
    with closing(changed.index.connect()) as db, db:
        db.execute("UPDATE chunk_meta SET profile='token-v1:16:3'")
    with pytest.raises(RagError, match="Index settings"):
        rag.index.check_compatible()
    assert rag.list_chunks(doc["document_id"]) == rows


@pytest.mark.parametrize("bad", ["15", "4097", "bad"])
def test_invalid_parent_budget(rag, monkeypatch, bad):
    monkeypatch.setenv("RAG_PARENT_SIZE", bad)
    with pytest.raises(RagError, match="Parent size|configuration"):
        Settings.read(None)
