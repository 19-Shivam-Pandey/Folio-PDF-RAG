"""Hybrid candidate fusion and a local, bounded cross-encoder second pass."""
import logging
from pathlib import Path
from threading import Lock

import numpy as np

log = logging.getLogger(__name__)


def fuse(*rankings, k=60):
    """Combine one-based ranks, count a passage only once per list, break ties stably."""
    scores, by_id = {}, {}
    for ranking in rankings:
        seen = set()
        for rank, hit in enumerate(ranking, 1):
            key = hit["chunk_id"]
            if key in seen:
                continue
            seen.add(key)
            by_id[key] = hit
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return [by_id[key] for key in sorted(scores, key=scores.get, reverse=True)]


class Reranker:
    def __init__(self, name):
        self.name = name
        self.model = None
        self.lock = Lock()
        self.unavailable = False

    def load(self):
        from huggingface_hub import try_to_load_from_cache
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = Path(self.name)
        if not path.is_dir():
            cached = try_to_load_from_cache(self.name, "config.json")
            if not isinstance(cached, str):
                raise FileNotFoundError("No cached cross-encoder")
            path = Path(cached).parent
        kwargs = dict(local_files_only=True, trust_remote_code=False, token=False)
        self.tokenizer = AutoTokenizer.from_pretrained(str(path.resolve()), **kwargs)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(path.resolve()), use_safetensors=True, **kwargs)
        if model.config.num_labels != 1:
            raise ValueError("Expected a single relevance score per pair")
        self.model = model.eval()

    def score(self, question, candidates):
        import torch
        with torch.inference_mode():
            batch = self.tokenizer([question] * len(candidates),
                                   [row["body"] for row in candidates],
                                   padding=True, truncation=True, max_length=384, return_tensors="pt")
            return self.model(**batch).logits[:, 0].cpu().numpy()

    def scores(self, question, candidates):
        if not candidates or self.name.lower() == "off":
            return None
        with self.lock:
            if self.unavailable:
                return None
            if self.model is None:
                try:
                    self.load()
                except Exception as exc:
                    self.unavailable = True
                    log.warning("Reranker unavailable (%s). Using RRF.", type(exc).__name__)
                    return None
            try:
                scores = self.score(question, candidates)
                if len(scores) != len(candidates) or not np.isfinite(scores).all():
                    raise ValueError("Invalid relevance scores")
                return scores
            except Exception as exc:
                log.warning("Reranking failed (%s). Using RRF.", type(exc).__name__)
                return None

    def rank(self, question, candidates):
        scores = self.scores(question, candidates) if len(candidates) > 1 else None
        if scores is None:
            return candidates
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [candidates[i] for i in order]


def retrieve(index, settings, reranker, question, query, original=None):
    """Use raw cosine only for the dense threshold and rank positions for fusion."""
    if settings.retrieval == "dense":
        return index.search(query, settings.top_k, settings.min_score)
    depth = max(12, 2 * settings.top_k)
    vector_hits = index.search(query, depth, settings.min_score)
    lexical_hits = index.lexical(question, depth)
    candidates = fuse(vector_hits, lexical_hits)[:depth]
    if getattr(settings, "context", False):
        originals = {row["chunk_id"]: row for row in candidates}
        ranked = reranker.rank(original or question, index.contextual(candidates))
        return [originals[row["chunk_id"]] for row in ranked[:settings.top_k]]
    return reranker.rank(original or question, candidates)[:settings.top_k]
