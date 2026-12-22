"""Real FTS5, RRF, migration, filtering and optional local model checks."""
from contextlib import closing
from dataclasses import replace
from unittest.mock import patch
import os

import numpy as np
import pytest

from rag_core import RagService, RagError
from rag_core.answers import UNKNOWN, answer
from rag_core.config import Settings
from rag_core.retrieval import Reranker, fuse, retrieve


def test_fusion():
    a, b, c = [{"chunk_id": i} for i in range(3)]
    assert fuse([a, b], [c, b]) == [b, a, c]
    assert fuse([a, a, b], [b]) == [b, a]
    assert fuse([], [b, c]) == [b, c]
    assert not fuse([], [])


def test_backfill_and_delete(tmp_path):
    path = tmp_path / "old.db"
    db = RagService(path).index
    doc = db.add("policy.pdf", 1, [(1, "The sprocket warranty runs for six years.")], [np.ones(1)])
    with closing(db.connect()) as conn, conn:
        conn.executescript("""
            DROP TRIGGER passage_insert;
            DROP TRIGGER passage_delete;
            DROP TRIGGER passage_update;
            DROP TABLE passage_fts;
        """)
    for _ in range(2):
        restored = RagService(path)
        matches = restored.index.lexical('sprockets OR "warranty" NEAR(*)', 4)
        assert [x["document_id"] for x in matches] == [doc["document_id"]]
        assert not restored.index.lexical("the and or ?", 4)
    restored.delete(doc["document_id"])
    with closing(restored.index.connect()) as conn:
        assert not conn.execute("SELECT rowid FROM passage_fts WHERE passage_fts MATCH 'sprocket'").fetchall()
    assert not RagService(path).index.lexical("warranty", 4)


def test_hybrid_rescue_and_order(tmp_path):
    rag = RagService(tmp_path / "union.db")
    rag.encoder.encode = lambda texts: np.array([[1., 0.]])
    cfg = replace(rag.settings, retrieval="hybrid", provider="offline", top_k=2, min_score=0.5)
    rag.settings = cfg
    rag.index.add("tech.pdf", 2, [(1, "Receipt processing."), (2, "The ZX90 warranty lasts 90 days.")],
                  [np.array([1., 0.]), np.array([0., 1.])])
    question = "What is the ZX90 warranty?"
    query = np.array([1., 0.])
    ranker = Reranker("off")
    assert [h["page"] for h in retrieve(rag.index, cfg, ranker, question, query)] == [1, 2]
    ranker.name = "fixture"
    ranker.model = object()
    with patch.object(ranker, "score", return_value=np.array([0.3, 0.9])):
        assert [h["page"] for h in retrieve(rag.index, cfg, ranker, question, query)] == [2, 1]
    ranker.name = "off"
    rag.reranker = ranker
    assert rag.ask(question)["sources"][0]["page"] == 2
    rag.settings = replace(cfg, retrieval="dense")
    assert rag.ask(question)["answer"] == UNKNOWN


def test_rank_fallback(tmp_path):
    rerank = Reranker(str(tmp_path))
    candidates = [{"body": "One"}, {"body": "Two"}]
    with patch.object(rerank, "load", side_effect=FileNotFoundError) as load:
        for _ in range(2):
            assert rerank.rank("query", candidates) == candidates
        load.assert_called_once()
    rerank = Reranker("fixture")
    rerank.model = object()
    with patch.object(rerank, "score", return_value=np.array([np.nan, 3.])):
        assert rerank.rank("query", candidates) == candidates


def test_definition_quality():
    settings = replace(Settings.read(None), provider="offline")
    bad = ["8 | Convection, conduction and radiation", "What is convection and conduction?",
           "A fan can accelerate convection in the room."]
    items = [dict(chunk_id=i, page=1, document="book.pdf", document_id="one", body=t)
             for i, t in enumerate(bad + ["Convection is heat transfer through moving fluids."])]
    assert answer(settings, "What is convection?", items[:-1]) == (UNKNOWN, [])
    assert answer(settings, "What is convection?", items)[1][0]["chunk_id"] == 3


def test_settings(monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVAL", "dense")
    monkeypatch.setenv("RAG_RERANK_MODEL", "off")
    cfg = Settings.read(None)
    assert (cfg.retrieval, cfg.reranker) == ("dense", "off")
    monkeypatch.setenv("RAG_RETRIEVAL", "invalid")
    with pytest.raises(RagError):
        Settings.read(None)


@pytest.mark.skipif(os.getenv("RAG_TEST_RERANK") != "1", reason="requires cached cross-encoder")
def test_real_cross_encoder():
    ranker = Reranker(Settings.read(None).reranker)
    candidates = [{"body": "What is a derivative, partial derivative, gradient and chain rule?"},
                  {"body": "The chain rule helps calculate derivatives through connected steps."},
                  {"body": "A derivative measures how fast something changes."}]
    assert ranker.rank("What is a derivative?", candidates)[0] == candidates[2]
    assert ranker.model is not None


@pytest.mark.parametrize("question", [
    "What is convection?", "Define convection", "What does convection mean?",
    "Can you give me a definition of convection?", "What is the meaning of convection?",
])
def test_paraphrases(tmp_path, question):
    rag = RagService(tmp_path / "meaning.sqlite3")
    rag.settings = replace(rag.settings, provider="offline")
    rag.reranker = Reranker("off")
    rag.encoder.encode = lambda _: np.array([[1.0]])
    rag.index.add("school.pdf", 3, [(3, "Convection is heat transfer through moving fluids.")],
                  [np.ones(1)])
    result = rag.ask(question)
    assert "moving fluids" in result["answer"]
    assert result["sources"][0]["page"] == 3


def test_rewrite_safety(tmp_path):
    rag = RagService(tmp_path / "meaning.sqlite3")
    rag.settings = replace(rag.settings, provider="offline")
    rag.reranker = Reranker("off")
    rag.encoder.encode = lambda _: np.array([[1.0]])
    rag.index.add("policy.pdf", 1, [(1, "The coating limit is 20 litres. "
                                         "The claims department is open on Friday.")], [np.ones(1)])
    for question in ("What is the costing limit?", "Define costing limit",
                     "What does the coating refund limit mean?", "When is the claims department closed?"):
        result = rag.ask(question)
        assert result["answer"] == UNKNOWN and result["sources"] == []
