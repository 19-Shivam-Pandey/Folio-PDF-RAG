# Design Note

## Chunking
Text is split with the embedding model's own tokenizer (offsets tracked) into **200 content tokens with 30 overlap**, capped at 254 tokens to fit MiniLM's window. Boundary priority is heading > paragraph > sentence > word, so chunks break at natural seams; a short remainder is pulled back to at least half the chunk size to avoid orphan slivers. Numbers, dates, and currency are never split mid-value, and each chunk stores its section heading for context. The profile is fingerprinted (`token-v1:200:30`); changing size or overlap forces re-ingestion, preventing mixed embeddings from two chunking schemes.

## Embedding / model choices
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` — 384-dim, local, fast on CPU, strong on English policy/FAQ phrasing. Trade-offs: English-centric, 256-token window (hence chunk cap); BGE-M3 was considered for multilingual but not evaluated.
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` — high precision on a small shortlist, small enough to run per request on CPU.
- **Answer LLM:** hosted Nemotron via NVIDIA (or Groq / any OpenAI-compatible endpoint); `RAG_PROVIDER=offline` needs no key; `RAG_PROVIDER=local` uses a Qwen GGUF fully offline; hosted calls fall back to local Qwen automatically when `RAG_HOSTED_FALLBACK=local`.

## Retrieval strategy
**Hybrid by default:** dense cosine search (cutoff 0.28, depth ≥ 2×top_k) runs in parallel with SQLite FTS5/BM25 (Porter-stemmed, stopwords filtered), and the two rankings are merged with **Reciprocal Rank Fusion (k=60)** before cross-encoder reranking to the final 4 passages. The keyword leg catches exact identifiers and rare terms whose cosine score sits below the cutoff; the dense leg catches paraphrases. Query typos are corrected (single-edit fuzzy match against the document vocabulary, guarded by unique-closest, first-letter and polarity checks) *before* retrieval so misspelled questions still hit.

## Grounding
Every claim must come from retrieved text. Extractive mode only emits sentences that pass a deterministic term gate (offline) or a reranker-thresholded semantic check, and hosted models in that mode may return *only* exactly the verified sentence set. Generative mode (`RAG_ANSWER_STYLE=generative`) lets the hosted model write free text but requires `[n]` citations; the server maps citations to stored chunks, rejects uncited output, and returns an abstention when the context lacks the answer. Quote text is filtered for prompt-injection patterns, and cross-document conflicts are surfaced rather than silently merged.

## Known limitations
English-only heuristics; the single-sentence gate in extractive mode can abstain when an answer spans sentences; 200-token chunks can split long facts (mitigated by overlap and neighbor options); no table/layout structure survives extraction; BM25 OR-matching admits weak candidates (the reranker compensates but adds latency); hosted answers depend on provider availability and add cost/latency; OCR is Windows-only and heuristic; there is no authentication (loopback-only by design).

## What I would improve next
Parent–child / late chunking for long answers, multilingual embeddings (BGE-M3), planner-driven query expansion for hosted mode, calibrated abstention thresholds instead of fixed cutoffs, NLI-based citation verification (does the cited sentence actually entail the claim?), a faithfulness/precision evaluation harness for generative answers, streaming responses, and Redis-backed shared caching with multi-user scopes and auth.
