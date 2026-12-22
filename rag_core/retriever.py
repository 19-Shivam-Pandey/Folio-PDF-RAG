"""Bounded dense and lexical retrieval with reciprocal rank fusion."""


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
